"""Command line interface.

    python -m tierctl replay TRACE [--policy balanced] [--profile workstation]
    python -m tierctl compare TRACE TRACE ... [--heat] [--json]
    python -m tierctl gen PROFILE [--seed N] [-o out.jsonl]
    python -m tierctl demo [--json]
    python -m tierctl explain TRACE PATH
    python -m tierctl selftest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PRESETS, PROFILES, Policy, preset
from .report import (
    compare_heat_rule,
    render_compare,
    render_events,
    render_run,
    run_trace,
    to_json,
)
from .trace import PROFILES as TRACE_PROFILES
from .trace import TraceError, generate, load_trace


def _policy_from_args(args) -> Policy:
    try:
        base = preset(args.policy) if args.policy else Policy()
    except KeyError as exc:
        raise SystemExit(str(exc)) from None
    overrides: dict = {}
    if args.profile:
        if args.profile not in PROFILES:
            raise SystemExit(f"unknown tier profile {args.profile!r}; choose from {', '.join(sorted(PROFILES))}")
        overrides.update(PROFILES[args.profile])
    if args.fast_mib is not None:
        overrides["tier0_capacity"] = int(args.fast_mib * 1024 * 1024)
    if args.heat_mode:
        overrides["heat_mode"] = args.heat_mode
    if args.parallel is not None:
        overrides["max_parallel"] = args.parallel
    if args.slow_read_mbps is not None:
        overrides["slow_read_bps"] = args.slow_read_mbps * 1_000_000
    if overrides:
        base = base.with_overrides(**overrides)
    return base


def _load(path: str):
    return load_trace(path)


def cmd_replay(args) -> int:
    trace = _load(args.trace)
    policy = _policy_from_args(args)
    run = run_trace(trace, policy, label=args.label or trace.name)
    if args.json:
        print(to_json(run))
    else:
        print(render_run(run, top=args.top))
    return 0


def cmd_compare(args) -> int:
    policy = _policy_from_args(args)
    if args.heat:
        for path in args.traces:
            trace = _load(path)
            print(compare_heat_rule(trace, policy, label=trace.name))
            print()
        return 0

    if len(args.traces) == 1:
        # Compare policies on one trace -- the usual question.
        trace = _load(args.traces[0])
        labels = args.policies or ["balanced", "eager", "lazy"]
        runs = []
        for name in labels:
            try:
                p = preset(name)
            except KeyError as exc:
                raise SystemExit(str(exc)) from None
            if args.fast_mib is not None or args.profile or args.heat_mode or args.parallel is not None:
                p = p.with_overrides(**{k: v for k, v in _policy_from_args(args).to_dict().items() if k in
                                        ("tier0_capacity", "heat_mode", "max_parallel", "fast_read_bps",
                                         "fast_write_bps", "slow_read_bps", "slow_write_bps",
                                         "fast_latency", "slow_latency", "reserve_bytes")})
            runs.append(run_trace(trace, p, label=name))
    else:
        runs = [run_trace(_load(path), policy, label=Path(path).stem) for path in args.traces]

    if args.json:
        print("[" + ",".join(to_json(r) for r in runs) + "]")
    else:
        print(render_compare(runs))
    return 0


def cmd_gen(args) -> int:
    trace = generate(args.profile, seed=args.seed, horizon=args.horizon)
    if args.out:
        trace.write(args.out)
        print(f"wrote {len(trace)} ops to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(trace.to_jsonl())
    return 0


def cmd_demo(args) -> int:
    runs = []
    for name in TRACE_PROFILES:
        trace = generate(name, seed=7)
        runs.append(run_trace(trace, Policy(), label=name))
    if args.json:
        print("[" + ",".join(to_json(r) for r in runs) + "]")
        return 0
    print("policy: balanced (tiered heat rule)")
    print()
    print(render_compare(runs))
    print()
    trap = generate("single-rule-trap", seed=7)
    print(compare_heat_rule(trap, Policy(), label="single-rule-trap"))
    return 0


def cmd_explain(args) -> int:
    trace = _load(args.trace)
    policy = _policy_from_args(args)
    run = run_trace(trace, policy, label=trace.name)
    print(run.engine.explain(args.path))
    if args.events:
        print()
        print(render_events(run, args.path, limit=args.events))
    return 0


def cmd_selftest(args) -> int:
    from .selftest import run_selftest

    return run_selftest(verbose=not args.quiet)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tierctl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def policy_opts(sp):
        sp.add_argument("--policy", choices=sorted(PRESETS), help="named policy preset")
        sp.add_argument("--profile", choices=sorted(PROFILES), help="named tier speed profile")
        sp.add_argument("--fast-mib", type=float, help="fast tier capacity in MiB")
        sp.add_argument("--heat-mode", choices=("tiered", "uniform"))
        sp.add_argument("--parallel", type=int)
        sp.add_argument("--slow-read-mbps", type=float)

    sp = sub.add_parser("replay", help="replay one trace")
    sp.add_argument("trace")
    sp.add_argument("--label")
    sp.add_argument("--top", type=int, default=6)
    sp.add_argument("--json", action="store_true")
    policy_opts(sp)
    sp.set_defaults(func=cmd_replay)

    sp = sub.add_parser("compare", help="compare policies, traces, or heat rules")
    sp.add_argument("traces", nargs="+")
    sp.add_argument("--policies", nargs="+")
    sp.add_argument("--heat", action="store_true", help="tiered vs uniform heat rule on each trace")
    sp.add_argument("--json", action="store_true")
    policy_opts(sp)
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("gen", help="generate a deterministic trace")
    sp.add_argument("profile", choices=TRACE_PROFILES)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--horizon", type=float, default=120.0)
    sp.add_argument("-o", "--out")
    sp.set_defaults(func=cmd_gen)

    sp = sub.add_parser("demo", help="run all built-in traces and compare")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("explain", help="why is this object where it is?")
    sp.add_argument("trace")
    sp.add_argument("path")
    sp.add_argument("--events", type=int, default=0)
    policy_opts(sp)
    sp.set_defaults(func=cmd_explain)

    sp = sub.add_parser("selftest", help="run the built-in invariant checks")
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_selftest)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except TraceError as exc:
        print(f"trace error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
