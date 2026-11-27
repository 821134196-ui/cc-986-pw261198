"""Policy knobs.

Every knob that changes a decision says what it trades away.  Defaults are a
"hybrid workstation": NVMe-class fast tier, SATA-class slow tier, enough fast
space for a working set but nowhere near the whole dataset.

``Policy.with_overrides`` forks a policy without mutating it; the CLI and the
comparison report use it heavily.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

MIB = 1024 * 1024
KIB = 1024


@dataclass(frozen=True)
class Policy:
    # --- tier geometry -------------------------------------------------------
    tier0_capacity: int = 64 * MIB
    """Bytes available on the fast tier.  Big enough to hold a working set of
    small files plus one or two large ones -- not a second copy of the disk,
    which is what makes the pressure behaviour observable."""

    tier1_capacity: int = 4 * 1024 * MIB
    """Bytes available on the slow tier.  Objects are never evicted from it:
    this is a two-directory manager, not a cache, so the slow tier is where
    everything lives.  Tracked so capacity accounting is honest."""

    fast_read_bps: float = 1_500_000_000.0
    fast_write_bps: float = 900_000_000.0
    slow_read_bps: float = 120_000_000.0
    slow_write_bps: float = 90_000_000.0
    fast_latency: float = 0.0002
    slow_latency: float = 0.003

    reserve_bytes: int = 8 * MIB
    """Free space the fast tier must still have after a promotion is admitted.
    This is the room a double copy and the next arriving hot object need; it
    is an absolute reserve rather than a fraction because a large object that
    is 90% of the tier must still be promotable into an otherwise empty
    tier."""

    # --- temperature: two rules, deliberately not one -----------------------
    heat_mode: str = "tiered"
    """``tiered`` charges directory-tree objects per logical visit and large
    sequential objects per byte streamed.  ``uniform`` charges both per
    access; it exists so a replay can show what a single rule costs."""

    small_size: int = 128 * KIB
    """Objects at or below this size are directory-tree objects."""

    w_small_base: float = 0.06
    """Heat per logical visit for a ``small_size`` object, multiplied by
    ``min(small_size / size, small_amp_cap)``.  Tiny files earn heat faster
    per visit, but not without bound."""

    w_small_meta: float = 0.002
    """Heat per metadata-only visit (list/stat), same size multiplier.  A
    listing is a weak signal: it says the name matters, not that the bytes do."""

    small_amp_cap: float = 4.0

    w_big_base: float = 0.15
    """Heat for streaming an entire ``big_size`` object once.  Large objects
    are charged per byte actually moved (``w_big_base * nbytes / size``) with
    no visit dedupe, so re-reading the same chunk is real demand while one
    sequential pass is one pass regardless of how it was chunked.  It takes
    about two full passes to become hot, versus two visits for a tiny file."""

    big_size: int = 64 * MIB
    """Nominal large-object size, documented for the heat scale."""

    hit_window: float = 1.0
    """For small objects, visits inside this window are one logical visit.
    A shell loop of ``cat`` should not mint a hot object."""

    heat_cap: float = 20.0

    uniform_w: float = 0.05
    """Per-access heat in ``uniform`` mode, for every object regardless of
    size or access pattern."""

    # --- promotion gate: does the move pay for itself? ----------------------
    promote_hot: float = 0.25
    """Minimum heat before a promotion is considered."""

    gate_factor: float = 1.25
    """Safety margin on break-even.  A promotion's cost is
    ``size/slow_read + size/fast_write``; its gain per access is
    ``size/slow_read + slow_lat - (size/fast_read + fast_lat)``.  The object
    must already show enough visits (logical visits for small objects,
    full-file passes for large ones) that the *observed* demand alone repays
    the copy with this margin.  No forecasting beyond what was seen: a single
    sequential pass must not buy a promotion on speculation."""

    # --- demotion / eviction -------------------------------------------------
    demote_watermark: float = 0.70
    """Once the fast tier is above this fraction, cold objects are demoted in
    the background so the next hot arrival finds room without waiting for an
    eviction pass.  Below it, demotion only happens on demand, when a queued
    promotion genuinely does not fit."""

    demote_factor: float = 0.4
    """Evict when heat is below ``promote_hot * demote_factor``.  The gap to
    the promotion threshold is hysteresis: a file promoted seconds ago is not
    immediately pushed back out."""

    idle_demote_sec: float = 8.0
    """A cold object must have been untouched this long before it is moved.
    Without this, the object just written on the way in is the coldest thing
    on the tier."""

    # --- scheduling ----------------------------------------------------------
    max_parallel: int = 2

    aging_per_sec: float = 0.9995
    """Continuous heat decay: halves in about 23 minutes.  Yesterday's hot
    file must not own the fast tier today."""

    contention_per_transfer: float = 0.5
    """Bandwidth a foreground reader on a tier loses per active transfer that
    touches that tier: effective rate is ``raw / (1 + share * transfers)``.
    One transfer halves the reader's rate; two thirds it.  This is the whole
    cost model -- there is no separate background throttle to double-count."""

    service_factor: float = 1.0
    """Scale on service times.  Lets a trace model a tier that is also busy
    with other workloads without changing capacity accounting."""

    def __post_init__(self) -> None:
        if self.heat_mode not in ("tiered", "uniform"):
            raise ValueError(f"unknown heat_mode {self.heat_mode!r}")
        if not 0.0 < self.demote_watermark <= 1.0:
            raise ValueError("demote_watermark must be in (0, 1]")
        if self.reserve_bytes < 0:
            raise ValueError("reserve_bytes must be non-negative")
        for name in ("small_size", "big_size", "tier0_capacity", "tier1_capacity"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
        if not 0.0 < self.aging_per_sec <= 1.0:
            raise ValueError("aging_per_sec must be in (0, 1]")

    @property
    def effective_reserve(self) -> int:
        """``reserve_bytes``, clamped so a small fast tier stays usable.  A
        reserve larger than a quarter of the tier would make the tier
        unadministrable; the clamp is reported in ``to_dict`` via the raw
        value, not this one."""
        return min(self.reserve_bytes, self.tier0_capacity // 4)

    def with_overrides(self, **overrides) -> "Policy":
        return replace(self, **overrides)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


PRESETS: dict[str, Policy] = {
    # The shipped default.
    "balanced": Policy(),
    # Moves anything that has been seen at all.  Cheap reads, expensive
    # writes: shows up as migration bytes and write amplification.
    "eager": Policy(
        promote_hot=0.01,
        gate_factor=0.0,
        demote_factor=0.2,
        max_parallel=3,
        reserve_bytes=2 * MIB,
        hit_window=0.0,
    ),
    # Only promotes what is unmistakably hot, and stays there.
    "lazy": Policy(promote_hot=0.9, gate_factor=3.0, demote_factor=0.5),
}

#: Named tier speed profiles.  "workstation" matches the Policy defaults;
#: the others are for traces recorded on different hardware.
PROFILES: dict[str, dict] = {
    "workstation": {},
    "hybrid-hdd": dict(
        slow_read_bps=140_000_000.0,
        slow_write_bps=110_000_000.0,
        slow_latency=0.006,
        fast_read_bps=2_000_000_000.0,
        fast_write_bps=1_200_000_000.0,
    ),
    # A loaded NAS: migration is visible in wall-clock terms.
    "loaded-nas": dict(
        slow_read_bps=35_000_000.0,
        slow_write_bps=25_000_000.0,
        slow_latency=0.010,
        fast_read_bps=300_000_000.0,
        fast_write_bps=180_000_000.0,
    ),
}


def preset(name: str) -> Policy:
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown policy preset {name!r}; choose from {', '.join(sorted(PRESETS))}") from None


def profile(name: str) -> dict:
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise KeyError(f"unknown tier profile {name!r}; choose from {', '.join(sorted(PROFILES))}") from None
