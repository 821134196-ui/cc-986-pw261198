"""Replayable access traces.

A trace is a JSON-lines file of timestamped operations, or the in-memory
equivalent.  Replaying the *same* trace against different policies is the only
fair way to compare them, so every run consumes the trace identically: the
engine never consults wall time and never uses randomness.

Schema -- one JSON object per line; blank lines and ``#`` comments ignored::

    {"op": "create", "t": 0.0,  "path": "proj/src/main.c", "size": 8192}
    {"op": "read",   "t": 0.1,  "path": "proj/src/main.c", "bytes": 4096}
    {"op": "read",   "t": 0.2,  "path": "media/raw.iso",   "bytes": 2097152}
    {"op": "write",  "t": 0.3,  "path": "proj/out/app.o",  "bytes": 4096}
    {"op": "stat",   "t": 0.4,  "path": "proj/README"}
    {"op": "list",   "t": 0.5,  "dir":  "proj/src"}
    {"op": "delete", "t": 0.6,  "path": "proj/out/app.o"}

Rules:

* ``t`` is seconds from the start and must be non-decreasing.
* ``path`` is POSIX-style and relative to the managed root.  The first event
  for a path must be ``create`` with a ``size``; a ``read`` may instead carry
  ``size`` to create implicitly.  Re-creating a path with a different size is
  a truncate: the object is replaced.
* ``read``/``write`` ``bytes`` default to the object size (a whole-file read).
* ``list`` produces a metadata-only visit for every object directly or
  transitively under ``dir`` that exists at that moment.
* ``delete`` on a missing path is an error -- a trace records what actually
  happened, so a silent no-op would hide a bug in the trace itself.

``generate`` builds deterministic traces with named workload shapes; they are
the fixtures the comparison report uses.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional

VALID_OPS = ("create", "read", "write", "stat", "list", "delete")
MIB = 1024 * 1024
KIB = 1024


class TraceError(ValueError):
    """A malformed trace.  Carries the 1-based line number when known."""

    def __init__(self, message: str, line: Optional[int] = None):
        self.line = line
        super().__init__(f"line {line}: {message}" if line else message)


@dataclass(frozen=True)
class Op:
    t: float
    kind: str
    path: str
    nbytes: int = 0
    size: Optional[int] = None

    def to_json(self) -> dict:
        out = {"op": self.kind, "t": round(self.t, 6)}
        if self.kind == "list":
            out["dir"] = self.path
        else:
            out["path"] = self.path
        if self.kind in ("read", "write") and self.nbytes:
            out["bytes"] = self.nbytes
        if self.size is not None:
            out["size"] = self.size
        return out


@dataclass
class Trace:
    name: str
    ops: list[Op] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self) -> Iterator[Op]:
        return iter(self.ops)

    @property
    def duration(self) -> float:
        return self.ops[-1].t if self.ops else 0.0

    @property
    def objects(self) -> dict[str, int]:
        """Final known size of every path that appears."""
        sizes: dict[str, int] = {}
        for op in self.ops:
            if op.kind == "create":
                sizes[op.path] = op.size or 0
            elif op.kind == "delete":
                sizes.pop(op.path, None)
            elif op.size is not None and op.path not in sizes:
                sizes[op.path] = op.size
        return sizes

    def total_read_bytes(self) -> int:
        return sum(op.nbytes for op in self.ops if op.kind == "read")

    def to_jsonl(self) -> str:
        lines = [json.dumps({"meta": {"name": self.name, **self.meta}}, sort_keys=True)]
        lines.extend(json.dumps(op.to_json(), sort_keys=True) for op in self.ops)
        return "\n".join(lines) + "\n"

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self.to_jsonl(), encoding="utf-8")


def parse_trace(lines: Iterable[str], *, name: str = "trace") -> Trace:
    ops: list[Op] = []
    meta: dict = {}
    last_t = 0.0
    sources: dict[str, int] = {}
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceError(f"invalid JSON: {exc.msg}", lineno) from None
        if not isinstance(rec, dict):
            raise TraceError("each line must be a JSON object", lineno)
        if "meta" in rec:
            meta.update(rec["meta"])
            if "name" in meta:
                name = str(meta["name"])
            continue

        kind = rec.get("op")
        if kind not in VALID_OPS:
            raise TraceError(f"unknown op {kind!r}", lineno)
        try:
            t = float(rec.get("t", 0.0))
        except (TypeError, ValueError):
            raise TraceError("t must be a number", lineno) from None
        if t < 0 or t < last_t:
            raise TraceError(f"t={t} is negative or goes backwards (last {last_t})", lineno)
        last_t = t

        path = rec.get("dir") if kind == "list" else rec.get("path")
        if not isinstance(path, str) or not path:
            raise TraceError("path must be a non-empty string", lineno)
        path = path.strip("/")
        if kind == "list":
            if path == ".":
                path = ""
            elif path.startswith("../") or "/../" in path or path == "..":
                raise TraceError("path escapes the managed root", lineno)

        nbytes = rec.get("bytes", 0)
        size = rec.get("size")
        for label, val in (("bytes", nbytes), ("size", size)):
            if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 0):
                raise TraceError(f"{label} must be a non-negative integer", lineno)

        if kind == "create":
            if size is None or size <= 0:
                raise TraceError("create needs a positive size", lineno)
        elif kind == "read" and rec.get("path") not in sources and size is None:
            raise TraceError("first reference to a path needs a size (or an earlier create)", lineno)
        if kind in ("read", "write") and nbytes:
            known = size if size is not None else sources.get(path)
            if known is not None and nbytes > known:
                raise TraceError(f"bytes ({nbytes}) exceed the object size ({known})", lineno)

        if kind == "create":
            sources[path] = size
        elif kind == "delete":
            if path not in sources:
                raise TraceError(f"delete of unknown path {path!r}", lineno)
            del sources[path]
        elif size is not None and path not in sources:
            sources[path] = size

        ops.append(Op(t=t, kind=kind, path=path, nbytes=int(nbytes or 0), size=size))

    return Trace(name=name, ops=ops, meta=meta)


def load_trace(path: str | Path) -> Trace:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceError(f"cannot read trace {p}: {exc}") from None
    return parse_trace(text.splitlines(), name=p.stem)


# ---------------------------------------------------------------------------
# Deterministic generators
# ---------------------------------------------------------------------------

PROFILES = ("mixed", "build", "media", "cold-start", "single-rule-trap")


def generate(profile: str = "mixed", seed: int = 7, *, horizon: float = 120.0) -> Trace:
    """Build a deterministic trace.  Same (profile, seed, horizon) always
    produces byte-identical output."""
    if profile not in PROFILES:
        raise TraceError(f"unknown profile {profile!r}; choose from {', '.join(PROFILES)}")
    rng = random.Random(f"{profile}:{seed}")
    builder = _Builder(rng, horizon)
    {
        "mixed": _gen_mixed,
        "build": _gen_build,
        "media": _gen_media,
        "cold-start": _gen_cold_start,
        "single-rule-trap": _gen_single_rule_trap,
    }[profile](builder)
    return builder.finish(profile)


class _Builder:
    def __init__(self, rng: random.Random, horizon: float):
        self.rng = rng
        self.horizon = horizon
        self.ops: list[Op] = []
        self.created: dict[str, int] = {}

    def create(self, t: float, path: str, size: int) -> None:
        self.ops.append(Op(max(t, 0.0), "create", path, size=size))
        self.created[path] = size

    def read(self, t: float, path: str, nbytes: Optional[int] = None) -> None:
        size = self.created[path]
        n = size if nbytes is None else min(nbytes, size)
        self.ops.append(Op(max(t, 0.0), "read", path, nbytes=n))

    def write(self, t: float, path: str, nbytes: int = 4096) -> None:
        self.ops.append(Op(max(t, 0.0), "write", path, nbytes=nbytes))

    def stat(self, t: float, path: str) -> None:
        self.ops.append(Op(max(t, 0.0), "stat", path))

    def list(self, t: float, path: str) -> None:
        self.ops.append(Op(max(t, 0.0), "list", path))

    def delete(self, t: float, path: str) -> None:
        self.ops.append(Op(max(t, 0.0), "delete", path))
        self.created.pop(path, None)

    def finish(self, name: str) -> Trace:
        # Stable sort keeps generation order for equal timestamps, so replayed
        # traces are byte-identical across runs.
        self.ops.sort(key=lambda op: op.t)
        return Trace(name=name, ops=self.ops)


def _poisson_offsets(rng: random.Random, rate: float, horizon: float) -> list[float]:
    out: list[float] = []
    t = 0.0
    while True:
        t += rng.expovariate(rate)
        if t > horizon:
            return out
        out.append(t)


def _gen_mixed(b: _Builder) -> None:
    """A workstation: a hot source tree, a media archive streamed in full
    passes, and intermittent build output that heats up mid-run."""
    rng, horizon = b.rng, b.horizon

    # Hot small tree: 60 files, 2-48 KiB, a few of them genuinely hot.
    srcs = [f"proj/src/mod{i:02d}.c" for i in range(40)]
    hdrs = [f"proj/include/h{i:02d}.h" for i in range(20)]
    for i, p in enumerate(srcs + hdrs):
        b.create(0.0, p, rng.randint(2 * KIB, 48 * KIB))
    hot = srcs[:6] + hdrs[:3]
    cold = srcs[20:] + hdrs[12:]

    # A deep directory listing that touches everything once.
    b.list(0.01, "proj")

    for t in _poisson_offsets(rng, 2.2, horizon):
        p = rng.choice(hot) if rng.random() < 0.72 else rng.choice(cold)
        b.read(t, p, rng.choice([4096, 8192, 16384, b.created[p]]))
        if rng.random() < 0.30:
            b.stat(t + 0.001, p)

    # Build output: 12 objects of 1-3 MiB, created and rewritten in waves so
    # one of them becomes hot while a demotion of its predecessor is running.
    objs = [f"proj/out/part{i:02d}.o" for i in range(12)]
    for i, p in enumerate(objs):
        b.create(2.0 + i * 0.05, p, rng.randint(1 * MIB, 3 * MIB))
    for wave in range(6):
        base = 8.0 + wave * 9.0
        for p in rng.sample(objs, 4):
            b.write(base + rng.random() * 2.0, p, rng.randint(64 * KIB, 256 * KIB))
        if wave == 3:
            # Hard re-read of one part, right after a quiet period.
            victim = objs[0]
            for k in range(12):
                b.read(base + 4.0 + k * 0.6, victim, 128 * KIB)

    # Media archive: 4 large files, 6-30 MiB, read sequentially in passes.
    # Created at t=0: the read stream starts at t~0 and a trace may not refer
    # to an object before it exists.
    media = []
    for i in range(4):
        p = f"media/raw{i}.iso"
        size = rng.randint(6 * MIB, 30 * MIB)
        b.create(0.0, p, size)
        media.append((p, size))
    size = media[0][1]
    for t in _poisson_offsets(rng, 1.0, horizon):
        p, sz = rng.choice(media)
        b.read(t, p, min(sz, rng.choice([256 * KIB, MIB, 4 * MIB])))
    # One archive is streamed end to end, twice, in 1 MiB chunks.
    p, sz = media[1]
    off = 0
    for chunk in range(0, sz, MIB):
        b.read(40.0 + chunk / (sz / 12.0), p, min(MIB, sz - chunk))
        off += 1
    for chunk in range(0, sz, MIB):
        b.read(78.0 + chunk / (sz / 10.0), p, min(MIB, sz - chunk))

    # A big file nobody reads must never earn fast-tier space.
    b.create(0.0, "media/cold-archive.tar", 40 * MIB)
    b.stat(60.0, "media/cold-archive.tar")

    # A file created and deleted again mid-run.
    b.create(15.0, "proj/tmp/scratch.bin", 4 * MIB)
    b.read(15.5, "proj/tmp/scratch.bin", 4 * MIB)
    b.delete(17.0, "proj/tmp/scratch.bin")


def _gen_build(b: _Builder) -> None:
    """Many small generated objects, one hot header read in a tight loop, and
    a large input archive streamed once."""
    rng, horizon = b.rng, b.horizon
    b.create(0.0, "build/input.tar", 48 * MIB)
    b.create(0.0, "build/config.h", 3 * KIB)
    for i in range(300):
        b.create(0.0, f"build/gen/obj{i:03d}.o", rng.randint(4 * KIB, 96 * KIB))
    names = [f"build/gen/obj{i:03d}.o" for i in range(300)]

    for t in _poisson_offsets(rng, 6.0, horizon):
        # Parallel compile: every file is touched once, few are touched again.
        b.read(t, rng.choice(names), rng.choice([4096, 8192]))
        if rng.random() < 0.5:
            b.read(t + 0.002, "build/config.h", 3 * KIB)
    for i in range(0, 48, 2):
        b.read(5.0 + i * 0.08, "build/input.tar", 2 * MIB)


def _gen_media(b: _Builder) -> None:
    """Large sequential streams dominate; small sidecars exist but are cold."""
    rng, horizon = b.rng, b.horizon
    files = []
    for i in range(6):
        p = f"media/clip{i}.mkv"
        sz = rng.randint(8 * MIB, 36 * MIB)
        b.create(0.0, p, sz)
        files.append((p, sz))
        b.create(0.0, f"media/clip{i}.nfo", rng.randint(1 * KIB, 6 * KIB))
    for t in _poisson_offsets(rng, 0.8, horizon):
        p, sz = rng.choice(files)
        b.read(t, p, min(sz, rng.choice([512 * KIB, MIB, 2 * MIB])))
    for p, sz in files[:2]:
        for off in range(0, sz, 2 * MIB):
            b.read(20.0 + off / (sz / 15.0), p, min(2 * MIB, sz - off))


def _gen_cold_start(b: _Builder) -> None:
    """Everything is cold, then a working set warms up gradually.  Shows
    promotion queues, the eviction pass, and reads served from the old copy
    while the fast tier is still filling."""
    rng, horizon = b.rng, b.horizon
    files = [f"data/f{i:03d}.bin" for i in range(80)]
    for p in files:
        b.create(0.0, p, rng.randint(64 * KIB, 900 * KIB))
    b.list(0.0, "data")
    for t in _poisson_offsets(rng, 3.0, horizon * 0.2):
        b.read(t, rng.choice(files), 32 * KIB)
    warm = rng.sample(files, 18)
    for t in _poisson_offsets(rng, 8.0, horizon * 0.6):
        shift = horizon * 0.2 + t
        for _ in range(rng.randint(1, 3)):
            b.read(shift, rng.choice(warm), rng.choice([32 * KIB, 64 * KIB]))
    for i, p in enumerate(files[70:]):
        b.delete(horizon - 5.0 + i * 0.2, p)


def _gen_single_rule_trap(b: _Builder) -> None:
    """The trace that separates the two rules.

    * One 24 MiB ISO is read in 30 tiny pieces -- a single-rule manager sees
      30 accesses and promotes 24 MiB it will never repay.
    * One 4 KiB config file is opened 80 times inside a tight loop -- a
      single-rule manager sees the same 80 events and treats it like any other
      file, so the genuinely hot object competes on equal footing with a
      write-once archive.
    * Two medium files are read once each, whole.

    A correct tiering rule separates them on byte volume and logical visits,
    not on raw event counts.
    """
    b.create(0.0, "media/big.iso", 24 * MIB)
    b.create(0.0, "conf/app.conf", 4 * KIB)
    b.create(0.0, "media/once-a.bin", 3 * MIB)
    b.create(0.0, "media/once-b.bin", 3 * MIB)
    for i in range(30):
        b.read(1.0 + i * 0.5, "media/big.iso", 24 * MIB // 30)
    for i in range(80):
        b.read(20.0 + i * 0.15, "conf/app.conf", 4 * KIB)
    b.read(60.0, "media/once-a.bin", 3 * MIB)
    b.read(61.0, "media/once-b.bin", 3 * MIB)
    b.list(70.0, "media")
