#!/usr/bin/env python3
"""Run the three scenarios the tool exists for, printing what each proves.

    python examples/walkthrough.py

Each scenario is built from explicit trace operations, so the numbers below
are reproducible and the causal chain is visible: change one timing and the
outcome changes for a reason you can name.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tierctl import Policy, Trace
from tierctl.engine import Engine
from tierctl.report import human_bytes, human_seconds
from tierctl.trace import Op

MIB = 1024 * 1024
KIB = 1024


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def replay(ops, policy, label):
    engine = Engine(policy, trace_name=label)
    metrics = engine.replay(Trace(label, ops))
    return engine, metrics


def scenario_heat_rules() -> None:
    rule("1. Two heat rules, same access count, opposite decisions")

    # 30 accesses to a 4 KiB file, spread over 15 s.
    small = [Op(0, "create", "conf/app.conf", size=4 * KIB)]
    t = 1.0
    for _ in range(30):
        small.append(Op(t, "read", "conf/app.conf", nbytes=4 * KIB))
        t += 0.5

    # 30 accesses to a 24 MiB file: one sequential pass, chunked.
    big = [Op(0, "create", "media/big.iso", size=24 * MIB)]
    t = 1.0
    for _ in range(30):
        big.append(Op(t, "read", "media/big.iso", nbytes=24 * MIB // 30))
        t += 0.5

    print("  (gate on = shipped; gate off shows what the heat rule alone decides)")
    for name, ops in (("4 KiB file, 30 visits", small), ("24 MiB file, 30 chunk reads", big)):
        for mode in ("tiered", "uniform"):
            for gate in (True, False):
                policy = Policy(heat_mode=mode, **({} if gate else {"gate_factor": 0.0}))
                engine, metrics = replay(ops, policy, f"{name}/{mode}")
                obj = next(iter(engine.ledger.objects.values()))
                print(
                    f"  {name:28s} rule={mode:7s} gate={'on ' if gate else 'off'} -> "
                    f"fast={'yes' if obj.on_fast else 'no ':3s} "
                    f"heat={obj.hot:5.3f} copied={human_bytes(metrics.total_migrate_bytes):>8s}"
                )


def scenario_stale_copy() -> None:
    rule("2. A read in flight across publish keeps the old copy alive")

    ops = [Op(0, "create", "data/big.bin", size=8 * MIB)]
    t = 1.0
    for _ in range(24):
        ops.append(Op(t, "read", "data/big.bin", nbytes=MIB))
        t += 0.01
    while t < 6.0:
        ops.append(Op(t, "read", "data/big.bin", nbytes=2 * MIB))
        t += 0.004

    policy = Policy(
        tier0_capacity=64 * MIB,
        reserve_bytes=4 * MIB,
        max_parallel=1,
        contention_per_transfer=0.0,
        slow_latency=0.02,
    )
    engine, metrics = replay(ops, policy, "stale")
    mig = metrics.migrations[0]
    print(f"  promotion {mig.started:.3f}s -> publish {mig.published:.3f}s -> release {mig.released:.3f}s")
    print(
        f"  reads served by the source copy while it was copying : "
        f"{metrics.role_count('src-while-copying')}"
    )
    print(
        f"  reads served by the destination copy after publish   : "
        f"{metrics.role_count('dst-after-publish')}"
    )
    print(
        f"  reads that held the stale source copy past publish   : "
        f"{metrics.role_count('stale-src-drained')}"
    )
    print(f"  old copy held {human_seconds(mig.source_held_after_publish)} after publish")


def scenario_rescue() -> None:
    rule("3. An object that heats up in the middle of its own demotion")

    ops = [Op(0, "create", "data/warm.bin", size=8 * MIB)]
    t = 1.0
    for _ in range(3):
        for _ in range(8):
            ops.append(Op(t, "read", "data/warm.bin", nbytes=MIB))
            t += 0.01
    t += 3048.6  # long enough for the object to go cold and start demoting
    for _ in range(120):
        ops.append(Op(t, "read", "data/warm.bin", nbytes=MIB))
        t += 0.05

    policy = Policy(
        tier0_capacity=64 * MIB,
        reserve_bytes=4 * MIB,
        demote_watermark=0.05,
        max_parallel=1,
        idle_demote_sec=2.0,
        # A slow slow-tier write makes the demotion long enough to interrupt.
        slow_write_bps=1_000_000.0,
    )
    engine, metrics = replay(ops, policy, "rescue")
    for mig in metrics.migrations:
        verdict = f"aborted: {mig.abort_reason}" if mig.aborted else "completed"
        print(
            f"  {mig.direction:6s} {mig.started:9.2f}s -> {mig.finish:9.2f}s "
            f"{human_bytes(mig.size):>10s} {verdict}"
        )
    print(f"  rescues: {engine.rescued}")
    print(f"  bytes copied by the aborted move: {human_bytes(metrics.wasted_bytes)}")


def main() -> int:
    scenario_heat_rules()
    scenario_stale_copy()
    scenario_rescue()
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
