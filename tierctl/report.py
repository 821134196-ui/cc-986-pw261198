"""Human-readable and machine-readable reports.

Two things the report must never conflate:

* **migration bytes** -- what the tier engine copied.  A policy can look
  thrifty and still make readers wait, or copy a lot and still be right.
* **read wait** -- what callers experienced.  Split by serving tier, and
  further split by *where the bytes came from relative to any migration of
  that object*: the source copy while it was still being copied, the
  destination after publish, or a stale source copy that had to outlive
  publish because a reader had it open.

The report also has a section on the in-flight ledger: peak double-copy bytes,
average hold time of the old copy after publish, aborted bytes, and every
migration that was deferred because the destination was tight.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from .config import Policy, preset, profile
from .engine import Engine
from .heat import effective_heat
from .metrics import ROLE_DST_PUBLISHED, ROLE_SRC_COPYING, ROLE_STALE_SRC, Metrics
from .trace import Trace

MIB = 1024 * 1024


def human_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    for unit, scale in (("KiB", 1024), ("MiB", 1024**2), ("GiB", 1024**3), ("TiB", 1024**4)):
        if n < scale * 1024 or unit == "TiB":
            return f"{n / scale:,.1f} {unit}"
    return f"{n} B"  # pragma: no cover


def human_seconds(s: float) -> str:
    if s < 1e-3:
        return f"{s * 1e6:,.0f} us"
    if s < 1:
        return f"{s * 1e3:,.2f} ms"
    if s < 120:
        return f"{s:,.3f} s"
    return f"{s / 60:,.1f} min"


@dataclass
class Run:
    """One policy applied to one trace, with everything the report needs."""

    label: str
    policy: Policy
    trace: Trace
    engine: Engine
    metrics: Metrics

    @property
    def summary(self) -> dict:
        return self.metrics.summary()


def run_trace(
    trace: Trace,
    policy: Optional[Policy] = None,
    *,
    label: str = "",
) -> Run:
    policy = policy or Policy()
    engine = Engine(policy, trace_name=trace.name)
    metrics = engine.replay(trace)
    return Run(label=label or trace.name, policy=policy, trace=trace, engine=engine, metrics=metrics)


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def render_run(run: Run, *, top: int = 5) -> str:
    s = run.summary
    m = run.metrics
    p = run.policy
    lines: list[str] = []
    add = lines.append

    add(f"== {run.label} ==")
    add(
        f"policy: heat={p.heat_mode} fast={human_bytes(p.tier0_capacity)} "
        f"reserve={human_bytes(p.reserve_bytes)} parallel={p.max_parallel}"
    )
    add(
        f"trace : {len(run.trace)} ops, {human_seconds(run.trace.duration)}, "
        f"{human_bytes(run.trace.total_read_bytes())} read"
    )
    add("")

    add("reads")
    add(f"  {s['reads']:,} reads  ({s['fast_reads']:,} fast / {s['slow_reads']:,} slow)  hit {s['hit_rate']:.1%}")
    add(
        f"  wait  total {human_seconds(s['wait_total_s'])}  "
        f"p50 {human_seconds(s['wait_p50_us'] / 1e6)}  "
        f"p95 {human_seconds(s['wait_p95_us'] / 1e6)}  "
        f"p99 {human_seconds(s['wait_p99_us'] / 1e6)}"
    )
    by_tier = s["wait_by_tier_s"]
    add(
        "  by tier  "
        + "  ".join(f"{t}: {human_seconds(by_tier.get(t, 0.0))}" for t in ("t0", "t1"))
    )
    add("")

    add("where a reader got its bytes")
    add(f"  steady copy                  {s['reads'] - s['reads_during_migration']:,}")
    add(f"  src copy, migration copying  {s['reads_src_while_copying']:,}   (source still serving; dest unpublished)")
    add(f"  dst copy, after publish      {s['reads_dst_after_publish']:,}   (switch is atomic)")
    add(f"  stale src, draining readers  {s['reads_stale_src_drained']:,}   (opened before publish)")
    add("")

    add("migration")
    add(
        f"  {s['migrations']:,} completed  {human_bytes(s['promote_bytes'])} up / "
        f"{human_bytes(s['demote_bytes'])} down  = {human_bytes(s['migrate_bytes'])}"
    )
    add(
        f"  {s['migrations_aborted']:,} aborted ({human_bytes(s['wasted_bytes'])} wasted)  "
        f"{s['promotions_deferred']:,} deferred"
    )
    add(
        f"  too large for the fast tier {m.too_large:,}  "
        f"declared hot {s['heat_declared_hot']:,}  hot but no payback {s['heat_false_positives']:,}"
    )
    add("")

    add("in-flight ledger")
    add(
        f"  peak double copy {human_bytes(s['peak_dual_bytes'])} across "
        f"{s['peak_dual_count']:,} objects"
    )
    add(f"  avg source hold after publish {human_seconds(s['avg_source_hold_after_publish_s'])}")
    add(f"  peak fast-tier use {human_bytes(s['peak_t0_used'])} of {human_bytes(p.tier0_capacity)}")
    adds = s["write_bytes_by_tier"]
    if adds:
        add("  writes " + "  ".join(f"{t}: {human_bytes(v)}" for t, v in sorted(adds.items())))
    add("")

    if m.migrations:
        add(f"last {min(top, len(m.migrations))} migrations")
        for mig in m.migrations[-top:]:
            end = "aborted" if mig.aborted else "ok"
            hold = mig.source_held_after_publish
            suffix = f", src held {human_seconds(hold)} after publish" if hold > 1e-6 and not mig.aborted else ""
            add(
                f"  {mig.started:9.2f}s {mig.obj_id:28s} {mig.direction:7s} {human_bytes(mig.size):>10s} "
                f"{mig.reason:16s} {end}{suffix}"
            )
        add("")
    return "\n".join(lines)


def render_compare(runs: list[Run]) -> str:
    if not runs:
        return "no runs"
    keys = [
        ("reads", "reads", str),
        ("hit_rate", "fast-tier hit", lambda v: f"{v:.1%}"),
        ("wait_total_s", "total read wait", human_seconds),
        ("wait_p95_us", "p95 read wait", lambda v: human_seconds(v / 1e6)),
        ("migrate_bytes", "migration bytes", human_bytes),
        ("promote_bytes", "  of which up", human_bytes),
        ("demote_bytes", "  of which down", human_bytes),
        ("wasted_bytes", "aborted bytes", human_bytes),
        ("migrations", "migrations", lambda v: f"{v:,}"),
        ("migrations_aborted", "aborted", lambda v: f"{v:,}"),
        ("promotions_deferred", "deferred", lambda v: f"{v:,}"),
        ("peak_dual_bytes", "peak double copy", human_bytes),
        ("avg_source_hold_after_publish_s", "avg stale hold", human_seconds),
        ("reads_src_while_copying", "reads on src copy", lambda v: f"{v:,}"),
        ("reads_dst_after_publish", "reads on dst copy", lambda v: f"{v:,}"),
        ("reads_stale_src_drained", "reads on stale src", lambda v: f"{v:,}"),
        ("heat_declared_hot", "declared hot", lambda v: f"{v:,}"),
        ("heat_false_positives", "hot but no payback", lambda v: f"{v:,}"),
    ]
    labels = [r.label for r in runs]
    width = max(28, *(len(lbl) for lbl in labels)) + 2
    lines = [f"{'metric':32s}" + "".join(f"{lbl:>{width}s}" for lbl in labels)]
    lines.append("-" * (32 + width * len(labels)))
    for key, name, fmt in keys:
        row = f"{name:32s}"
        for run in runs:
            row += f"{fmt(run.summary[key]):>{width}s}"
        lines.append(row)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Comparison of the single heat rule against the two-rule design
# ---------------------------------------------------------------------------

def compare_heat_rule(trace: Trace, base: Optional[Policy] = None, *, label: str = "") -> str:
    """Compare the two-rule design against a single per-access rule.

    Two experiments, because the pay-back gate can mask the difference:

    1. **With the gate** -- the shipped behaviour.  The gate is rule-blind
       (it compares observed I/O seconds), so if both rules' heat lands above
       the threshold the byte counts are identical and the only visible
       difference is *which objects were declared hot*.  That is a real and
       useful result: the gate, not the heat rule, is doing the protecting.
    2. **Gate off** -- what the heat rule alone would decide.  This is the
       honest way to expose a bad rule: it shows the bytes the rule alone
       would have spent.  It is not a recommendation, and the report says so.
    """
    base = base or Policy()
    tiered = run_trace(trace, base, label="tiered")
    uniform = run_trace(trace, base.with_overrides(heat_mode="uniform"), label="uniform")
    lines = [
        f"heat rule comparison on {label or trace.name}",
        "",
        "with the pay-back gate in place (shipped behaviour)",
        "",
        render_compare([tiered, uniform]),
        "",
        _explain_rule_difference(tiered, uniform),
    ]

    if tiered.summary["migrate_bytes"] == uniform.summary["migrate_bytes"]:
        raw = base.with_overrides(gate_factor=0.0)
        t_raw = run_trace(trace, raw, label="tiered, no gate")
        u_raw = run_trace(trace, raw.with_overrides(heat_mode="uniform"), label="uniform, no gate")
        lines += [
            "",
            "the gate masked the rule difference; here is what each rule decides alone",
            "",
            render_compare([t_raw, u_raw]),
            "",
            "This second table is diagnostic only: it removes the rule-independent",
            "check that a promotion must repay its own copy.",
        ]
    return "\n".join(lines)


def _explain_rule_difference(tiered: Run, uniform: Run) -> str:
    lines = []
    t_sum, u_sum = tiered.summary, uniform.summary
    tiered_copies = t_sum["migrate_bytes"]
    uniform_copies = u_sum["migrate_bytes"]
    if tiered_copies < uniform_copies:
        lines.append(
            f"tiered copied {human_bytes(uniform_copies - tiered_copies)} less."
        )
    elif uniform_copies < tiered_copies:
        lines.append(
            f"uniform copied {human_bytes(tiered_copies - uniform_copies)} less; "
            "that is restraint only if hot data still reaches the fast tier."
        )

    hit_delta = t_sum["hit_rate"] - u_sum["hit_rate"]
    if abs(hit_delta) >= 0.005:
        better = "tiered" if hit_delta > 0 else "uniform"
        lines.append(
            f"{better} served {abs(hit_delta):.1%} more reads from the fast tier"
            f" ({t_sum['fast_reads']:,} vs {u_sum['fast_reads']:,})."
        )

    wait_delta = t_sum["wait_total_s"] - u_sum["wait_total_s"]
    if abs(wait_delta) > 1e-6:
        better = "tiered" if wait_delta < 0 else "uniform"
        lines.append(
            f"{better} readers waited {human_seconds(abs(wait_delta))} "
            f"{'less' if wait_delta > 0 else 'more'} in total than the other rule."
        )

    if u_sum["heat_false_positives"]:
        lines.append(
            f"uniform flagged {u_sum['heat_false_positives']} object(s) hot that could not repay "
            f"their own copy; tiered flagged {t_sum['heat_false_positives']}."
        )

    # The honest summary: bytes are not a score on their own.
    if tiered_copies > uniform_copies and t_sum["wait_total_s"] > u_sum["wait_total_s"]:
        lines.append(
            "On this trace the single rule did win: fewer bytes copied and less waiting. "
            "Check whether the working set is actually small-file-heavy before generalising."
        )
    elif tiered_copies < uniform_copies and t_sum["wait_total_s"] < u_sum["wait_total_s"]:
        lines.append("Both ledgers favour the two-rule design on this trace.")
    return "\n".join(lines) if lines else "the two rules produced identical results on this trace."


def render_events(run: Run, path: Optional[str] = None, *, limit: int = 60) -> str:
    lines = []
    events = run.metrics.events
    if path is not None:
        events = [e for e in events if e.obj == path]
    for e in events[-limit:]:
        lines.append(f"{e.t:9.3f}s  {e.kind:13s}  {e.obj:30s} {e.detail}")
    return "\n".join(lines)


def to_json(run: Run) -> str:
    payload = {
        "label": run.label,
        "trace": run.trace.name,
        "policy": run.policy.to_dict(),
        "summary": run.summary,
        "tiers": {
            name: {
                "capacity": tier.capacity,
                "used": tier.used,
                "fill": tier.fill,
            }
            for name, tier in run.engine.tiers.items()
        },
        "objects": {
            oid: {
                "size": obj.size,
                "tiers": obj.tiers,
                "heat": round(effective_heat(run.policy, obj, run.engine.now), 4),
                "visits": obj.visits,
                "reads": obj.reads,
                "bytes_read": obj.bytes_read,
            }
            for oid, obj in run.engine.ledger.objects.items()
        },
        "migrations": [
            {
                "obj": mig.obj_id,
                "direction": mig.direction,
                "size": mig.size,
                "started": mig.started,
                "finished": mig.finish,
                "published": mig.published,
                "released": mig.released,
                "reason": mig.reason,
                "aborted": mig.aborted,
                "abort_reason": mig.abort_reason,
                "bytes_copied": mig.bytes_copied,
            }
            for mig in run.metrics.migrations
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True)
