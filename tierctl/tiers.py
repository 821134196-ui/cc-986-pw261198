"""Tiers, copies and the ledger of objects.

A tier is a directory with a hard byte capacity.  An object may be resident on
one tier, or on two while a migration is in flight.  Being explicit about
*copies* rather than a single "location" is what lets the engine answer "who
serves the reader right now" and "when may the old copy go".

Copy lifecycle during a move from ``src`` to ``dst``::

    dst copy created (published=False, bytes charged immediately)
    ... copy runs; reads are served by the published src copy ...
    publish: dst.published = True; src.stale = True  (atomic rename)
    release: src is detached once src.readers == 0

A stale copy can still be held by readers that opened it before publication;
it is never handed to a new reader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


class Tier:
    __slots__ = ("name", "capacity", "used", "read_bps", "write_bps", "latency", "busy_until")

    def __init__(self, name: str, capacity: int, read_bps: float, write_bps: float, latency: float):
        self.name = name
        self.capacity = capacity
        self.read_bps = read_bps
        self.write_bps = write_bps
        self.latency = latency
        self.used = 0
        self.busy_until = 0.0
        """Timeline instant the foreground queue on this tier is drained."""

    @property
    def free(self) -> int:
        return self.capacity - self.used

    @property
    def fill(self) -> float:
        return self.used / self.capacity if self.capacity else 0.0

    def can_hold(self, size: int) -> bool:
        return size <= self.free

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Tier({self.name}, {self.used}/{self.capacity})"


class Copy:
    """One physical copy of an object on one tier."""

    __slots__ = ("tier", "published", "stale", "readers", "last_io")

    def __init__(self, tier: Tier, published: bool = True):
        self.tier = tier
        self.published = published
        self.stale = False
        self.readers = 0
        self.last_io = 0.0

    @property
    def reclaimable(self) -> bool:
        return self.readers == 0

    @property
    def serving(self) -> bool:
        """May this copy answer a *new* read?"""
        return self.published and not self.stale

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        flags = ("p" if self.published else "u") + ("s" if self.stale else "-")
        return f"Copy({self.tier.name}, {flags}, readers={self.readers})"


@dataclass
class ObjectState:
    id: str
    size: int
    origin: str
    kind: str = "small"
    hot: float = 0.0
    heat_t: float = 0.0
    """Timestamp ``hot`` is current for.  Decay is applied lazily."""
    visits: int = 0
    """Logical visits (small) / read operations (large).  Drives the
    ``min_visits`` promotion gate."""
    meta_visits: int = 0
    reads: int = 0
    bytes_read: int = 0
    writes: int = 0
    bytes_written: int = 0
    first_seen: float = 0.0
    last_access: float = -1.0
    last_visit: float = -1.0
    last_cache_hit: Optional[bool] = None
    last_migrated: float = -1e9
    last_meta_access: float = -1.0
    copies: dict[str, Copy] = field(default_factory=dict)
    pinned: bool = False

    # -- locations -------------------------------------------------------------
    @property
    def tiers(self) -> list[str]:
        return list(self.copies)

    @property
    def dual(self) -> bool:
        return len(self.copies) >= 2

    @property
    def on_fast(self) -> bool:
        return "t0" in self.copies

    def copy_on(self, tier_name: str) -> Optional[Copy]:
        return self.copies.get(tier_name)

    def where(self) -> str:
        return "+".join(self.tiers) if self.tiers else "none"

    def serving_tier(self) -> Optional[str]:
        """Which copy answers a new read.  Fast tier wins when both copies are
        current, which is exactly the window between publish and release."""
        for name in ("t0", "t1"):
            copy = self.copies.get(name)
            if copy is not None and copy.serving:
                return name
        # Nothing published-and-fresh: an object that is mid-copy still has
        # its source copy both published and fresh, so this is reachable only
        # after an external inconsistency.  Fall back to any published copy.
        for name, copy in self.copies.items():
            if copy.published:
                return name
        return sorted(self.copies)[0] if self.copies else None

    def stale_copies(self) -> list[str]:
        return [name for name, copy in self.copies.items() if copy.stale]

    def reader_count(self, tier_name: str) -> int:
        copy = self.copies.get(tier_name)
        return copy.readers if copy else 0

    # -- counters --------------------------------------------------------------
    def note_read(self, nbytes: int, cache_hit: bool, now: float) -> None:
        self.reads += 1
        self.bytes_read += nbytes
        self.last_access = now
        self.last_cache_hit = cache_hit

    def note_write(self, nbytes: int, now: float) -> None:
        self.writes += 1
        self.bytes_written += nbytes
        self.last_access = now


class Ledger:
    """All objects plus the tiers they live on.  Keeps byte accounting exact;
    every attach/detach goes through here.

    The double-copy totals are maintained incrementally.  They are sampled on
    every scheduling pass, and recomputing them from all objects would make
    the engine quadratic in the number of files.
    """

    def __init__(self, tiers: dict[str, Tier]):
        self.tiers = tiers
        self.objects: dict[str, ObjectState] = {}
        self._dual_bytes = 0
        self._dual_count = 0
        # Objects per tier, maintained on attach/detach.  The scheduler asks
        # "what is on the fast tier" on every operation, so answering that by
        # scanning every known object would make the engine quadratic.
        self._by_tier: dict[str, set[str]] = {name: set() for name in tiers}

    # -- mutation -------------------------------------------------------------
    def add(self, obj: ObjectState) -> None:
        self.objects[obj.id] = obj

    def attach(self, obj: ObjectState, tier_name: str, published: bool = True) -> Copy:
        existing = obj.copies.get(tier_name)
        if existing is not None:
            return existing
        tier = self.tiers[tier_name]
        if obj.size > tier.free:
            raise CapacityError(
                f"{obj.id} ({obj.size} B) does not fit on {tier_name} "
                f"(free {tier.free} B of {tier.capacity} B)"
            )
        copy = Copy(tier, published=published)
        obj.copies[tier_name] = copy
        self._by_tier.setdefault(tier_name, set()).add(obj.id)
        tier.used += obj.size
        if len(obj.copies) == 2:
            self._dual_bytes += obj.size
            self._dual_count += 1
        return copy

    def detach(self, obj: ObjectState, tier_name: str) -> None:
        copy = obj.copies.pop(tier_name, None)
        if copy is None:
            return
        members = self._by_tier.get(tier_name)
        if members is not None:
            members.discard(obj.id)
        copy.tier.used -= obj.size
        if copy.tier.used < 0:  # pragma: no cover - ledger bug guard
            copy.tier.used = 0
        if len(obj.copies) == 1:
            self._dual_bytes -= obj.size
            self._dual_count -= 1

    def remove(self, obj: ObjectState) -> None:
        for name in list(obj.copies):
            self.detach(obj, name)
        self.objects.pop(obj.id, None)

    # -- queries --------------------------------------------------------------
    def occupants(self, tier_name: str) -> list[ObjectState]:
        members = self._by_tier.get(tier_name, ())
        objects = self.objects
        stale = [oid for oid in members if oid not in objects]
        if stale:  # pragma: no cover - ledger bug guard
            for oid in stale:
                members.discard(oid)
        return [objects[oid] for oid in members if oid in objects]

    def dual_bytes(self) -> int:
        return self._dual_bytes

    def dual_count(self) -> int:
        return self._dual_count

    def snapshot(self) -> dict[str, list[str]]:
        return {o.id: o.tiers for o in self.objects.values()}


class CapacityError(Exception):
    """Raised when an object cannot fit on a tier even after eviction."""


@dataclass
class Migration:
    """One background copy, from ``src`` to ``dst``.

    The destination copy is attached (and its bytes charged) when the copy
    starts, but not published until the copy completes.  A read arriving in
    between is served by the still-published source copy.  At publish the
    source becomes *stale*: no new reader may use it, but a reader that opened
    it before publish keeps it alive through ``hold_until``.  ``released`` is
    when the stale copy finally goes.

    ``bytes_copied`` is what the engine really moved: the whole object on
    success, a proportional prefix if the copy is aborted.
    """

    obj_id: str
    src: str
    dst: str
    size: int
    reason: str
    started: float
    finish: float
    generation: int = 0
    bytes_copied: int = 0
    published: Optional[float] = None
    released: Optional[float] = None
    aborted: bool = False
    abort_reason: str = ""
    active: bool = True
    hold_until: float = 0.0
    """Latest instant a reader holds the source copy open.  Set before the
    copy finishes, so publish can decide whether the old copy is free."""

    @property
    def direction(self) -> str:
        return "promote" if self.dst == "t0" else "demote"

    @property
    def duration(self) -> float:
        return max(0.0, self.finish - self.started)

    @property
    def release_at(self) -> Optional[float]:
        if self.published is None:
            return None
        return max(self.published, self.hold_until)

    @property
    def source_held_after_publish(self) -> float:
        if self.published is None:
            return 0.0
        end = self.released if self.released is not None else self.release_at or self.published
        return max(0.0, end - self.published)


def make_tiers(policy) -> dict[str, Tier]:
    return {
        "t0": Tier(
            "t0", policy.tier0_capacity, policy.fast_read_bps, policy.fast_write_bps, policy.fast_latency
        ),
        "t1": Tier(
            "t1", policy.tier1_capacity, policy.slow_read_bps, policy.slow_write_bps, policy.slow_latency
        ),
    }
