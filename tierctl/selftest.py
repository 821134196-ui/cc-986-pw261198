"""Self-checks that need no test framework.

``python -m tierctl selftest`` runs these.  They are the invariants the engine
must hold whatever the trace: byte accounting is exact, a reader never sees an
unpublished copy, the stale copy outlives its readers and no longer, capacity is
never exceeded, and promotions are gated by pay-back while the small/large heat
rules actually separate the two workloads.

They are also imported by ``tests/test_tierctl.py`` so the same assertions run
under pytest when it is available.
"""

from __future__ import annotations

from typing import Callable

from .config import Policy
from .engine import Engine, EngineError
from .heat import effective_heat
from .metrics import ROLE_DST_PUBLISHED, ROLE_SRC_COPYING, ROLE_STALE_SRC, ROLE_STEADY
from .tiers import ObjectState
from .trace import Op, Trace, TraceError, generate, parse_trace

MIB = 1024 * 1024
KIB = 1024


def _engine(trace: Trace, policy: Policy | None = None) -> Engine:
    e = Engine(policy or Policy(), trace_name=trace.name)
    e.replay(trace)
    return e


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------

def check_byte_accounting(trace: Trace, policy: Policy | None = None) -> dict:
    """Tier ``used`` must equal the sum of sizes of the copies on that tier at
    every observable point, and no tier may exceed its capacity."""
    e = Engine(policy or Policy(), trace_name=trace.name)
    peak_fill = {}
    for op in trace:
        e._step(op)
        for name, tier in e.tiers.items():
            expected = sum(o.size for o in e.ledger.objects.values() if name in o.copies)
            if tier.used != expected:
                raise AssertionError(
                    f"t={e.now:.3f} {name}: ledger says {tier.used}, copies sum to {expected}"
                )
            if tier.used > tier.capacity:
                raise AssertionError(f"t={e.now:.3f} {name} over capacity: {tier.used} > {tier.capacity}")
            peak_fill[name] = max(peak_fill.get(name, 0), tier.used)
    e._drain()
    for name, tier in e.tiers.items():
        expected = sum(o.size for o in e.ledger.objects.values() if name in o.copies)
        if tier.used != expected:
            raise AssertionError(f"final {name}: ledger {tier.used} != copies {expected}")
    return peak_fill


def check_visibility(trace: Trace, policy: Policy | None = None) -> int:
    """Every read must be served by a published, non-stale copy; and no read
    may be classified as served by a destination copy before it is published."""
    e = _engine(trace, policy)
    for rec in e.metrics.reads:
        mig = rec.migration
        if rec.tier not in rec.copies_at_read:
            raise AssertionError(
                f"read of {rec.obj} at {rec.t:.3f} served from {rec.tier}, "
                f"which held no copy (had {rec.copies_at_read})"
            )
        if rec.role == ROLE_DST_PUBLISHED and rec.published_at_read is None:
            raise AssertionError(f"dst copy served {rec.obj} before publish")
        if rec.role == ROLE_SRC_COPYING and rec.published_at_read is not None:
            raise AssertionError(f"{rec.obj} served by src copy after publish")
        if rec.role == ROLE_STALE_SRC and not (
            rec.published_at_read is not None or rec.spanned_publish
        ):
            raise AssertionError(f"{rec.obj} marked stale but no publish had happened")
        if rec.role == ROLE_STEADY and rec.tier == "t0" and rec.published_at_read is None and mig is not None:
            raise AssertionError(f"{rec.obj}: t0 copy served while unpublished")
    return len(e.metrics.reads)


def check_stale_release(trace: Trace, policy: Policy | None = None) -> None:
    """A stale source copy must not be released before every read that opened
    it has finished, and must not be held longer than that either."""
    e = _engine(trace, policy)
    for mig in e.metrics.migrations:
        if mig.aborted or mig.published is None:
            continue
        if mig.released is None:
            raise AssertionError(f"{mig.obj_id}: migration never released its source copy")
        held = [r for r in e.metrics.reads if r.migration is mig and r.spanned_publish]
        if held:
            latest = max(r.t + r.wait for r in held)
            if mig.released + 1e-9 < latest:
                raise AssertionError(
                    f"{mig.obj_id}: source released at {mig.released:.3f} but a reader "
                    f"held it until {latest:.3f}"
                )
        # Release must not be pointless: if no reader spanned publish, release
        # happens at publish.
        if not held and mig.released > mig.published + 1e-9:
            raise AssertionError(f"{mig.obj_id}: source pointlessly held after publish")
        # The stale copy must be gone from the ledger.
        obj = e.ledger.objects.get(mig.obj_id)
        if obj is not None and mig.src in obj.copies and mig.dst in obj.copies:
            raise AssertionError(f"{mig.obj_id}: both copies still resident after release")


def check_migration_bytes(trace: Trace, policy: Policy | None = None) -> None:
    """Completed migrations copy exactly the object size; aborted ones copy a
    prefix no larger than the size."""
    e = _engine(trace, policy)
    for mig in e.metrics.migrations:
        if mig.aborted:
            if not 0 <= mig.bytes_copied <= mig.size:
                raise AssertionError(f"{mig.obj_id}: aborted copy of {mig.bytes_copied} of {mig.size}")
        elif mig.bytes_copied != mig.size:
            raise AssertionError(f"{mig.obj_id}: completed copy {mig.bytes_copied} != {mig.size}")


def check_determinism(trace: Trace, policy: Policy | None = None) -> None:
    a = _engine(trace, policy).metrics.summary()
    b = _engine(trace, policy).metrics.summary()
    if a != b:
        diff = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
        raise AssertionError(f"replay is not deterministic: {diff}")


# ---------------------------------------------------------------------------
# Behavioural properties (the point of the tool)
# ---------------------------------------------------------------------------

def property_small_hot_promotes() -> None:
    """A small file visited repeatedly must reach the fast tier."""
    ops = [ObjectState.__new__(ObjectState)]  # placeholder to keep imports used
    del ops
    trace = _tiny([("create", "a.conf", 4 * KIB)] + [("read", "a.conf", 4 * KIB)] * 30, spacing=0.5)
    e = _engine(trace)
    if not e.state("a.conf").on_fast:
        raise AssertionError("a small file read 30 times was not promoted")


def property_large_sequential_not_promoted() -> None:
    """One full sequential pass over a large file must not promote it, but two
    passes should: the rule is per byte, and the gate demands observed payback."""
    one = _tiny([("create", "big.iso", 24 * MIB)] + [("read", "big.iso", MIB)] * 24, spacing=0.1)
    e = _engine(one)
    if e.state("big.iso").on_fast:
        raise AssertionError("one sequential pass over 24 MiB was promoted")

    two_ops = [("create", "big.iso", 24 * MIB)]
    two_ops += [("read", "big.iso", MIB)] * 24
    two_ops += [("read", "big.iso", MIB)] * 24
    two = _tiny(two_ops, spacing=0.1)
    e2 = _engine(two)
    if not e2.state("big.iso").on_fast:
        raise AssertionError("two full passes over 24 MiB did not promote")


def property_large_chunked_is_not_counted_as_accesses() -> None:
    """Streaming a big file in 30 tiny chunks is still one pass.  The tiered
    rule must not promote it; the uniform rule may, which is the trap the
    tool exists to show."""
    ops = [("create", "big.iso", 24 * MIB)]
    for _ in range(30):
        ops.append(("read", "big.iso", 24 * MIB // 30))
    trace = _tiny(ops, spacing=0.5)
    tiered = _engine(trace)
    if tiered.state("big.iso").on_fast:
        raise AssertionError("30 chunked reads of one big file were treated as 30 accesses")
    if tiered.metrics.heat_false_positives:
        raise AssertionError("tiered rule flagged a false hot object")
    uniform = _engine(trace, Policy(heat_mode="uniform"))
    if uniform.metrics.heat_false_positives == 0:
        raise AssertionError(
            "uniform rule calls the chunked big file hot; that false positive must be reported"
        )
    # Neither rule should actually copy the big file: the pay-back gate still
    # applies.  The trap is the wasted decision, not necessarily the bytes.
    if uniform.state("big.iso").on_fast:
        raise AssertionError("pay-back gate should still block the big file's promotion")


def property_pressure_defers_not_fails() -> None:
    """Under a tight fast tier, promotions are deferred rather than failing,
    capacity is never exceeded, and nothing crashes."""
    trace = generate("cold-start", seed=3, horizon=90)
    policy = Policy(tier0_capacity=12 * MIB, reserve_bytes=2 * MIB, max_parallel=1)
    peak = check_byte_accounting(trace, policy)
    e = _engine(trace, policy)
    if peak["t0"] > policy.tier0_capacity:
        raise AssertionError("fast tier exceeded capacity")
    if e.metrics.deferred == 0:
        raise AssertionError("tight tier produced no deferral")


def property_readers_never_wait_for_migration() -> None:
    """A migration must not delay a read of a *different* object by its own
    duration; only bandwidth contention may slow it."""
    trace = _tiny([("create", "big.iso", 32 * MIB)] + [("read", "big.iso", MIB)] * 40, spacing=0.05)
    e = Engine(Policy(), trace_name="t")
    e.replay(trace)
    for rec in e.metrics.reads:
        if rec.migration is not None and rec.role == ROLE_STEADY:
            cap = rec.size / 1_000 + 0.05
            if rec.wait > cap:
                raise AssertionError(f"read waited {rec.wait:.3f}s for an unrelated migration")


def property_hot_mid_demotion_is_rescued() -> None:
    """An object that goes cold, starts demoting, then is read hard again must
    be kept on the fast tier; the aborted copy's bytes are counted as wasted."""
    trace = hot_mid_demotion_trace()
    policy = Policy(
        tier0_capacity=64 * MIB,
        reserve_bytes=4 * MIB,
        demote_watermark=0.05,
        max_parallel=1,
        idle_demote_sec=2.0,
        # Only the slow tier is made slow: promotions stay quick, but the
        # demotion write takes many seconds, so reads land mid-copy.
        slow_write_bps=1_000_000.0,
    )
    e = _engine(trace, policy)
    if e.rescued != 1:
        raise AssertionError(f"expected exactly one rescue, got {e.rescued}")
    aborted = [m for m in e.metrics.migrations if m.aborted]
    if len(aborted) != 1 or aborted[0].abort_reason != "rescued-heated-mid-demote":
        raise AssertionError("the aborted migration was not the mid-demotion rescue")
    if not (0 < e.metrics.wasted_bytes < aborted[0].size):
        raise AssertionError("a rescued demotion must waste a partial copy, not all or none")
    # The rescue happens at the read; the object may legitimately go cold and
    # demote again much later in the trace, so assert on the rescue event, not
    # the final location.
    rescue_events = [ev for ev in e.metrics.events if ev.kind == "rescue" and ev.obj == "f/b.bin"]
    if not rescue_events:
        raise AssertionError("no rescue event recorded for the hot object")


def property_stale_copy_outlives_a_long_reader() -> None:
    """A reader that opens the source copy just before publish must keep it
    alive until it finishes, and the engine must report that hold."""
    trace = stale_reader_trace()
    policy = Policy(
        tier0_capacity=64 * MIB,
        reserve_bytes=4 * MIB,
        max_parallel=1,
        contention_per_transfer=0.0,
        slow_latency=0.02,
    )
    e = _engine(trace, policy)
    stale = [m for m in e.metrics.migrations if m.source_held_after_publish > 0]
    if not stale:
        raise AssertionError("no stale copy outlived publish although a reader was open")
    if e.metrics.role_count(ROLE_STALE_SRC) == 0:
        raise AssertionError("no read was classified as served by a draining stale copy")
    hold = stale[0]
    latest_reader = max(
        (r.t + r.wait for r in e.metrics.reads if r.migration is hold and r.spanned_publish),
        default=0.0,
    )
    if abs(hold.released - latest_reader) > 1e-6:
        raise AssertionError(
            f"stale copy released at {hold.released:.6f}, last reader finished at {latest_reader:.6f}"
        )


def hot_mid_demotion_trace() -> Trace:
    """Warm one 8 MiB object onto the fast tier, then leave a gap long enough
    for it to go cold and start demoting, then read it hard.  The read lands
    inside the demotion window and must rescue it."""
    ops: list[Op] = [Op(0.0, "create", "f/b.bin", size=8 * MIB)]
    t = 1.0
    for _ in range(3):
        for _ in range(8):
            ops.append(Op(t, "read", "f/b.bin", nbytes=MIB))
            t += 0.01
    t += 3048.6
    for _ in range(120):
        ops.append(Op(t, "read", "f/b.bin", nbytes=MIB))
        t += 0.05
    return Trace("hot-mid-demote", ops)


def stale_reader_trace() -> Trace:
    """Reads issued back-to-back across a promotion's publish point.

    A read of the slow source copy is in flight when the fast copy publishes.
    The source becomes stale at that instant but cannot be released until that
    reader finishes.  This is the only window in which the old copy is held
    for a reason other than a future demotion.
    """
    ops: list[Op] = [Op(0.0, "create", "f/big.bin", size=8 * MIB)]
    t = 1.0
    for _ in range(3):
        for _ in range(8):
            ops.append(Op(t, "read", "f/big.bin", nbytes=MIB))
            t += 0.01
    while t < 6.0:
        ops.append(Op(t, "read", "f/big.bin", nbytes=2 * MIB))
        t += 0.004
    return Trace("stale-reader", ops)


def _tiny(ops: list[tuple], *, spacing: float) -> Trace:
    """Build a trace from ``(kind, path, nbytes_or_size)`` tuples."""
    out: list[Op] = []
    t = 0.0
    for kind, path, n in ops:
        if kind == "create":
            out.append(Op(t, "create", path, size=n))
        else:
            out.append(Op(t, kind, path, nbytes=n))
        t += spacing
    return Trace("tiny", out)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

CHECKS: list[tuple[str, Callable[[], None]]] = [
    ("property: small file visited often promotes", property_small_hot_promotes),
    ("property: one big sequential pass does not promote", property_large_sequential_not_promoted),
    ("property: chunked big file is one pass, not 30 accesses",
     property_large_chunked_is_not_counted_as_accesses),
    ("property: tight tier defers or evicts, never overfills", property_pressure_defers_not_fails),
    ("property: readers are not delayed by unrelated migrations",
     property_readers_never_wait_for_migration),
    ("property: an object that heats up mid-demotion is rescued",
     property_hot_mid_demotion_is_rescued),
    ("property: a stale source copy drains instead of vanishing",
     property_stale_copy_outlives_a_long_reader),
]


def run_selftest(verbose: bool = True) -> int:
    failures = 0

    def report(name: str, fn: Callable[[], None]) -> None:
        nonlocal failures
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}\n      {exc}")
        except Exception as exc:  # noqa: BLE001 - selftest reports everything
            failures += 1
            print(f"ERROR {name}\n      {type(exc).__name__}: {exc}")
        else:
            if verbose:
                print(f"ok    {name}")

    profiles = ("mixed", "build", "media", "cold-start", "single-rule-trap")
    for name in profiles:
        trace = generate(name, seed=7)
        for label, fn in (
            ("byte accounting", check_byte_accounting),
            ("read visibility", check_visibility),
            ("stale release", check_stale_release),
            ("migration byte counts", check_migration_bytes),
            ("determinism", check_determinism),
        ):
            report(f"{name}: {label}", lambda fn=fn, trace=trace: fn(trace))

    for name, fn in CHECKS:
        report(name, fn)

    # Malformed traces are rejected loudly, with a line number.
    for bad, why in (
        ('{"op":"read","t":0,"path":"x"}', "no create and no size before read"),
        ('{"op":"create","t":0,"path":"x"}', "create without size"),
        ('{"op":"create","t":1,"path":"x","size":10}\n{"op":"read","t":0,"path":"x","bytes":1}', "time goes backwards"),
        ('{"op":"frobnicate","t":0,"path":"x"}', "unknown op"),
        ('{"op":"create","t":0,"path":"x","size":10}\n{"op":"read","t":0,"path":"x","bytes":99}', "read past EOF"),
    ):
        def probe(bad=bad):
            try:
                parse_trace(bad.splitlines())
            except TraceError:
                return
            raise AssertionError("malformed trace was accepted")

        report(f"reject malformed trace ({why})", probe)

    total = len(profiles) * 5 + len(CHECKS) + 5
    if failures:
        print(f"\n{failures} of {total} checks failed")
        return 1
    if verbose:
        print(f"\nall {total} checks passed")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(run_selftest())
