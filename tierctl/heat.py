"""Temperature: how access turns into heat, and whether a move pays for itself.

There are two rules, on purpose:

**Directory-tree objects** (``size <= small_size``) are charged per *logical
visit*, not per byte read.  Opening a 4 KiB config file costs almost nothing,
so the manager can afford to learn that it is hot -- but a shell loop of 500
``cat``s must not mint a hot object, so visits inside ``hit_window`` collapse
into one.  Metadata-only visits carry less weight than byte visits.

**Large sequential objects** are charged per *byte streamed*:
``w_big_base * nbytes / size`` with no dedupe.  One full pass is one pass no
matter how it was chunked; re-reading the same chunk is real demand.  A 20 MiB
ISO streamed once does not move to the fast tier, while a 4 KiB file opened
twice does.

A single ``uniform`` rule is also available (``heat_mode="uniform"``) so a
replay can show what "one size fits all" costs.

The promotion gate is separate from heat and is measured in *seconds of I/O*:
a move costs ``size * (1/slow_read + 1/fast_write)``, and the demand seen so
far must already have cost at least ``gate_factor`` times that much.  No
forecasting beyond observed demand: a single sequential pass cannot buy a
promotion on speculation.
"""

from __future__ import annotations

from .tiers import ObjectState


def is_small(policy, obj: ObjectState) -> bool:
    return obj.size <= policy.small_size


def effective_heat(policy, obj: ObjectState, now: float) -> float:
    """Heat after continuous decay, materialized lazily per object."""
    elapsed = now - obj.heat_t
    if elapsed <= 0:
        return obj.hot
    return obj.hot * (policy.aging_per_sec ** elapsed)


def add_heat(policy, obj: ObjectState, weight: float, now: float) -> float:
    """Materialize decay, add heat, clamp, and return the amount added."""
    obj.hot = min(policy.heat_cap, effective_heat(policy, obj, now) + weight)
    obj.heat_t = now
    return weight


def small_amplifier(policy, obj: ObjectState) -> float:
    return min(policy.small_size / obj.size, policy.small_amp_cap)


def metadata_visit(policy, obj: ObjectState, now: float) -> float:
    """A listing/stat-style visit.  Returns heat added.

    Small objects get a weak bump, once per hit window; large objects get a
    negligible one -- listing a media directory must not drag a 4 GiB file
    onto the fast tier.
    """
    if policy.heat_mode == "uniform":
        return add_heat(policy, obj, policy.uniform_w, now)

    if obj.last_meta_access >= 0 and now - obj.last_meta_access < policy.hit_window:
        return 0.0
    obj.last_meta_access = now
    obj.meta_visits += 1
    weight = policy.w_small_meta * small_amplifier(policy, obj) if is_small(policy, obj) else policy.w_small_meta
    return add_heat(policy, obj, weight, now)


def byte_access(policy, obj: ObjectState, nbytes: int, now: float) -> float:
    """One read operation.  Returns heat added."""
    if policy.heat_mode == "uniform":
        # The single-rule mode: every object, whatever its size or access
        # pattern, earns the same heat per access.  ``visits`` is still
        # counted so reports can compare like with like.
        obj.visits += 1
        return add_heat(policy, obj, policy.uniform_w, now)

    if is_small(policy, obj):
        # Visit windows are *anchored*: a burst counts as one visit per
        # window, not one visit total.  A sliding window would let an endless
        # stream of accesses count once; an anchored one counts the duration
        # of the burst, which is what "this file is being used hard" means.
        if obj.last_visit >= 0 and now - obj.last_visit < policy.hit_window:
            return 0.0
        obj.last_visit = now
        obj.visits += 1
        weight = policy.w_small_base * small_amplifier(policy, obj)
        return add_heat(policy, obj, weight, now)

    # Large object: per byte streamed, no visit dedupe.  Chunking a sequential
    # pass does not multiply its weight, but rereading is real demand.
    obj.visits += 1
    weight = policy.w_big_base * (nbytes / obj.size)
    return add_heat(policy, obj, weight, now)


def observed_demand_seconds(policy, obj: ObjectState) -> float:
    """I/O seconds the *observed* demand would have saved on the fast tier.

    Byte service plus per-access latency, using only counters.  This is what
    the gate compares against copy cost.
    """
    per_byte_gain = max(0.0, 1.0 / policy.slow_read_bps - 1.0 / policy.fast_read_bps)
    per_access_gain = max(0.0, policy.slow_latency - policy.fast_latency)
    return obj.bytes_read * per_byte_gain + obj.reads * per_access_gain


def copy_cost_seconds(policy, size: int) -> float:
    return size / policy.slow_read_bps + size / policy.fast_write_bps


def worth_promoting(policy, obj: ObjectState, now: float) -> bool:
    """Heat gate + break-even gate + a minimum evidence floor."""
    return promotion_verdict(policy, obj, now)[0]


def promotion_verdict(policy, obj: ObjectState, now: float) -> tuple[bool, str]:
    """``(promote?, reason)``.  The reason distinguishes "not hot enough" from
    "hot, but the observed demand would not repay the copy".  The second is a
    false positive of the heat rule, and the tiered rule is calibrated so that
    large sequential objects never produce it."""
    heat_now = effective_heat(policy, obj, now)
    if heat_now < policy.promote_hot:
        return False, "cold"
    if is_small(policy, obj) and obj.visits < 2:
        return False, "one-visit"
    if policy.gate_factor <= 0.0:
        return True, "hot"
    if observed_demand_seconds(policy, obj) >= policy.gate_factor * copy_cost_seconds(policy, obj.size):
        return True, "hot"
    return False, "no-payback"


def worth_keeping(policy, obj: ObjectState, now: float) -> bool:
    """Hysteresis floor for demotion."""
    return effective_heat(policy, obj, now) >= policy.promote_hot * policy.demote_factor


def priority(policy, obj: ObjectState, now: float) -> float:
    """Scarce fast-tier space goes to the most heat per byte."""
    return effective_heat(policy, obj, now) / max(obj.size, 1)
