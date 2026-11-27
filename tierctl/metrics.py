"""What a replay can prove.

The report is built on two ledgers that are deliberately kept apart: bytes the
tier engine copied, and time callers spent waiting.  A policy that looks good
on one is often bad on the other, which is the whole point of comparing them.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # pragma: no cover
    from .tiers import Migration


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] * (1 - (pos - lo)) + sorted_values[hi] * (pos - lo)


#: Where the bytes for a read came from, relative to any migration of that
#: object.  These names are the report's vocabulary for "where does the reader
#: get data while the move is unfinished".
ROLE_STEADY = "steady"
ROLE_SRC_COPYING = "src-while-copying"
ROLE_DST_PUBLISHED = "dst-after-publish"
ROLE_STALE_SRC = "stale-src-drained"


@dataclass
class ReadRecord:
    t: float
    obj: str
    size: int
    tier: str
    wait: float
    role: str
    migration: Optional["Migration"] = None
    # set at completion if this read outlived the publish of the copy it held
    spanned_publish: bool = False
    published_at_read: Optional[float] = None
    """``migration.published`` as it stood when the read was *served*, or None
    if the copy had not been published yet.  The migration's final published
    timestamp is later in the timeline, so validation must use this one."""
    copies_at_read: tuple[str, ...] = ()
    """Tiers holding this object the instant the read was served.  Kept on
    the record because the ledger moves on: a validator must not judge a read
    against the object's final location."""


@dataclass
class Event:
    t: float
    kind: str
    obj: str
    detail: str


class Metrics:
    def __init__(self) -> None:
        self.reads: list[ReadRecord] = []
        self.migrations: list["Migration"] = []
        self.events: list[Event] = []

        self.copy_bytes = {"promote": 0, "demote": 0}
        self.wasted_bytes = 0
        self.aborted = 0
        self.deferred = 0
        self.too_large = 0
        self.heat_false_positives = 0
        self.heat_declared_hot = 0
        self.peak_dual_bytes = 0
        self.peak_dual_count = 0
        self.peak_t0_used = 0
        self.t0_samples: list[tuple[float, int]] = []
        self.dual_samples: list[tuple[float, int]] = []

        self._waits: list[float] = []
        self._wait_by_tier: dict[str, list[float]] = defaultdict(list)
        self._read_bytes_by_tier: dict[str, int] = defaultdict(int)
        self._role_counts: Counter = Counter()
        self._write_bytes_by_tier: dict[str, int] = defaultdict(int)
        self._holds: list[float] = []

    # -- recording ------------------------------------------------------------
    def record_read(self, rec: ReadRecord) -> None:
        self.reads.append(rec)
        self._waits.append(rec.wait)
        self._wait_by_tier[rec.tier].append(rec.wait)
        self._read_bytes_by_tier[rec.tier] += rec.size
        self._role_counts[rec.role] += 1

    def record_write(self, tier: str, nbytes: int) -> None:
        self._write_bytes_by_tier[tier] += nbytes

    def record_migration(self, mig: "Migration") -> None:
        self.migrations.append(mig)
        if mig.aborted:
            self.aborted += 1
            self.wasted_bytes += mig.bytes_copied
        else:
            self.copy_bytes[mig.direction] += mig.bytes_copied
            if mig.published is not None:
                self._holds.append(mig.source_held_after_publish)

    def event(self, t: float, kind: str, obj: str, detail: str) -> None:
        self.events.append(Event(t, kind, obj, detail))

    def sample(self, t: float, t0_used: int, dual_bytes: int, dual_count: int) -> None:
        self.t0_samples.append((t, t0_used))
        self.dual_samples.append((t, dual_bytes))
        if dual_bytes > self.peak_dual_bytes:
            self.peak_dual_bytes = dual_bytes
            self.peak_dual_count = dual_count
        self.peak_t0_used = max(self.peak_t0_used, t0_used)

    # -- derived --------------------------------------------------------------
    @property
    def total_reads(self) -> int:
        return len(self.reads)

    @property
    def fast_reads(self) -> int:
        return sum(1 for r in self.reads if r.tier == "t0")

    @property
    def slow_reads(self) -> int:
        return sum(1 for r in self.reads if r.tier == "t1")

    @property
    def hit_rate(self) -> float:
        return self.fast_reads / self.total_reads if self.reads else 0.0

    @property
    def total_wait(self) -> float:
        return sum(self._waits)

    @property
    def total_migrate_bytes(self) -> int:
        return self.copy_bytes["promote"] + self.copy_bytes["demote"]

    @property
    def completed_migrations(self) -> int:
        return len(self.migrations) - self.aborted

    def wait_percentile(self, q: float) -> float:
        return percentile(sorted(self._waits), q)

    def role_count(self, role: str) -> int:
        return self._role_counts.get(role, 0)

    def read_bytes_by_tier(self) -> dict[str, int]:
        return dict(self._read_bytes_by_tier)

    def write_bytes_by_tier(self) -> dict[str, int]:
        return dict(self._write_bytes_by_tier)

    def avg_source_hold(self) -> float:
        return sum(self._holds) / len(self._holds) if self._holds else 0.0

    def summary(self) -> dict:
        return {
            "reads": self.total_reads,
            "fast_reads": self.fast_reads,
            "slow_reads": self.slow_reads,
            "hit_rate": self.hit_rate,
            "wait_total_s": self.total_wait,
            "wait_p50_us": self.wait_percentile(0.50) * 1e6,
            "wait_p95_us": self.wait_percentile(0.95) * 1e6,
            "wait_p99_us": self.wait_percentile(0.99) * 1e6,
            "wait_by_tier_s": {tier: sum(v) for tier, v in self._wait_by_tier.items()},
            "migrate_bytes": self.total_migrate_bytes,
            "promote_bytes": self.copy_bytes["promote"],
            "demote_bytes": self.copy_bytes["demote"],
            "wasted_bytes": self.wasted_bytes,
            "migrations": self.completed_migrations,
            "migrations_aborted": self.aborted,
            "promotions_deferred": self.deferred,
            "heat_false_positives": self.heat_false_positives,
            "heat_declared_hot": self.heat_declared_hot,
            "reads_during_migration": self.role_count(ROLE_SRC_COPYING)
            + self.role_count(ROLE_DST_PUBLISHED)
            + self.role_count(ROLE_STALE_SRC),
            "reads_src_while_copying": self.role_count(ROLE_SRC_COPYING),
            "reads_dst_after_publish": self.role_count(ROLE_DST_PUBLISHED),
            "reads_stale_src_drained": self.role_count(ROLE_STALE_SRC),
            "avg_source_hold_after_publish_s": self.avg_source_hold(),
            "peak_dual_bytes": self.peak_dual_bytes,
            "peak_dual_count": self.peak_dual_count,
            "peak_t0_used": self.peak_t0_used,
            "write_bytes_by_tier": self.write_bytes_by_tier(),
        }
