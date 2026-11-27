"""Regression tests.

Runs under pytest when installed::

    pytest -q

and standalone (the environment used to build this had no pytest)::

    python -m tests.test_tierctl
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tierctl import selftest  # noqa: E402
from tierctl.config import PRESETS, Policy, preset, profile  # noqa: E402
from tierctl.engine import Engine  # noqa: E402
from tierctl.metrics import (  # noqa: E402
    ROLE_DST_PUBLISHED,
    ROLE_SRC_COPYING,
    ROLE_STALE_SRC,
    percentile,
)
from tierctl.report import (  # noqa: E402
    compare_heat_rule,
    human_bytes,
    render_compare,
    render_run,
    run_trace,
    to_json,
)
from tierctl.tiers import CapacityError, Ledger, ObjectState, make_tiers  # noqa: E402
from tierctl.trace import Op, Trace, TraceError, generate, parse_trace  # noqa: E402

MIB = 1024 * 1024
KIB = 1024


class TestTraceParsing(unittest.TestCase):
    def test_minimal_trace(self):
        trace = parse_trace(
            [
                "# comment",
                '{"op":"create","t":0,"path":"a/b","size":100}',
                '{"op":"read","t":1,"path":"a/b","bytes":100}',
            ]
        )
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace.objects, {"a/b": 100})

    def test_implicit_create_from_size(self):
        trace = parse_trace(['{"op":"read","t":0,"path":"x","size":50,"bytes":10}'])
        self.assertEqual(trace.objects, {"x": 50})

    def test_rejects_unknown_op(self):
        with self.assertRaises(TraceError) as ctx:
            parse_trace(['{"op":"chmod","t":0,"path":"x","size":1}'])
        self.assertIn("unknown op", str(ctx.exception))

    def test_rejects_backwards_time(self):
        with self.assertRaises(TraceError) as ctx:
            parse_trace(
                [
                    '{"op":"create","t":5,"path":"x","size":1}',
                    '{"op":"read","t":4,"path":"x","bytes":1}',
                ]
            )
        self.assertEqual(ctx.exception.line, 2)

    def test_rejects_delete_of_unknown(self):
        with self.assertRaises(TraceError):
            parse_trace(['{"op":"delete","t":0,"path":"ghost"}'])

    def test_rejects_read_past_eof(self):
        with self.assertRaises(TraceError) as ctx:
            parse_trace(['{"op":"create","t":0,"path":"x","size":10}',
                         '{"op":"read","t":1,"path":"x","bytes":11}'])
        self.assertIn("exceed", str(ctx.exception))

    def test_rejects_bad_json_with_line(self):
        with self.assertRaises(TraceError) as ctx:
            parse_trace(['{"op":"create",'])
        self.assertEqual(ctx.exception.line, 1)

    def test_recreate_with_new_size_is_valid(self):
        trace = parse_trace(
            [
                '{"op":"create","t":0,"path":"x","size":10}',
                '{"op":"delete","t":1,"path":"x"}',
                '{"op":"create","t":2,"path":"x","size":20}',
            ]
        )
        self.assertEqual(trace.objects, {"x": 20})

    def test_roundtrip_jsonl(self):
        trace = generate("mixed", seed=1)
        text = trace.to_jsonl()
        again = parse_trace(text.splitlines())
        self.assertEqual(len(trace), len(again))
        self.assertEqual(trace.objects, again.objects)

    def test_generation_is_deterministic(self):
        a = generate("mixed", seed=42).to_jsonl()
        b = generate("mixed", seed=42).to_jsonl()
        self.assertEqual(a, b)
        c = generate("mixed", seed=43).to_jsonl()
        self.assertNotEqual(a, c)


class TestHeatRules(unittest.TestCase):
    def _engine(self, trace, **overrides):
        e = Engine(Policy(**overrides), trace_name=trace.name)
        e.replay(trace)
        return e

    def test_small_file_hot_promotes(self):
        selftest.property_small_hot_promotes()

    def test_single_sequential_pass_not_promoted(self):
        selftest.property_large_sequential_not_promoted()

    def test_chunked_big_file_is_one_pass(self):
        selftest.property_large_chunked_is_not_counted_as_accesses()

    def test_uniform_rule_false_positive_is_reported(self):
        ops = [Op(0, "create", "big.iso", size=24 * MIB)]
        t = 0.0
        for _ in range(30):
            ops.append(Op(t, "read", "big.iso", nbytes=24 * MIB // 30))
            t += 0.5
        trace = Trace("trap", ops)
        uniform = self._engine(trace, heat_mode="uniform")
        self.assertGreater(uniform.metrics.heat_false_positives, 0)
        self.assertEqual(uniform.metrics.copy_bytes["promote"], 0)

    def test_metadata_visit_does_not_promote_big_file(self):
        trace = parse_trace(
            [
                '{"op":"create","t":0,"path":"media/a.iso","size":%d}' % (64 * MIB),
                '{"op":"list","t":1,"dir":"media"}',
                '{"op":"stat","t":2,"path":"media/a.iso"}',
            ]
        )
        e = self._engine(trace)
        self.assertNotIn("t0", e.state("media/a.iso").tiers)

    def test_two_passes_repay_the_copy(self):
        ops = [Op(0, "create", "big.iso", size=24 * MIB)]
        t = 0.0
        for _ in range(48):
            ops.append(Op(t, "read", "big.iso", nbytes=MIB))
            t += 0.05
        e = self._engine(Trace("t", ops))
        self.assertIn("t0", e.state("big.iso").tiers)


class TestCopyLifecycle(unittest.TestCase):
    def test_reader_never_sees_unpublished_copy(self):
        selftest.check_visibility(generate("mixed", seed=7))

    def test_source_copy_released_after_readers(self):
        selftest.property_stale_copy_outlives_a_long_reader()

    def test_mid_demotion_rescue(self):
        selftest.property_hot_mid_demotion_is_rescued()

    def test_aborted_copy_counts_partial_bytes(self):
        trace = selftest.hot_mid_demotion_trace()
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
        e = Engine(policy)
        e.replay(trace)
        aborted = [m for m in e.metrics.migrations if m.aborted]
        self.assertEqual(len(aborted), 1)
        self.assertGreater(aborted[0].bytes_copied, 0)
        self.assertLess(aborted[0].bytes_copied, aborted[0].size)
        self.assertEqual(e.metrics.wasted_bytes, aborted[0].bytes_copied)

    def test_both_copies_never_resident_after_release(self):
        for name in ("mixed", "build", "media"):
            trace = generate(name, seed=3)
            e = Engine(Policy())
            e.replay(trace)
            for obj in e.ledger.objects.values():
                self.assertLessEqual(len(obj.copies), 1, f"{name}:{obj.id} still dual-resident")


class TestCapacity(unittest.TestCase):
    def test_byte_accounting_is_exact(self):
        for name in ("mixed", "cold-start", "media"):
            selftest.check_byte_accounting(generate(name, seed=5))

    def test_tight_tier_defers_or_evicts(self):
        selftest.property_pressure_defers_not_fails()

    def test_capacity_is_never_exceeded_mid_flight(self):
        trace = generate("cold-start", seed=9, horizon=120)
        e = Engine(Policy(tier0_capacity=10 * MIB, reserve_bytes=2 * MIB))
        peak = 0
        for op in trace:
            e._step(op)
            peak = max(peak, e.tiers["t0"].used)
            self.assertLessEqual(e.tiers["t0"].used, e.tiers["t0"].capacity)
        self.assertLessEqual(peak, 10 * MIB)

    def test_ledger_rejects_overfill(self):
        tiers = make_tiers(Policy(tier0_capacity=100))
        ledger = Ledger(tiers)
        obj = ObjectState(id="x", size=200, origin="t1")
        ledger.add(obj)
        with self.assertRaises(CapacityError):
            ledger.attach(obj, "t0")

    def test_object_larger_than_tier_is_never_promoted(self):
        trace = parse_trace(
            [
                '{"op":"create","t":0,"path":"huge","size":%d}' % (MIB),
            ]
            + ['{"op":"read","t":%d,"path":"huge","bytes":%d}' % (i + 1, MIB // 8) for i in range(40)]
        )
        e = Engine(Policy(tier0_capacity=MIB // 2, reserve_bytes=0))
        e.replay(trace)
        self.assertNotIn("t0", e.state("huge").tiers)
        # It is counted once as unfittable, not deferred on every read.
        self.assertEqual(e.metrics.too_large, 1)
        self.assertEqual(e.metrics.deferred, 0)


class TestDeterminismAndAccounting(unittest.TestCase):
    def test_replay_is_deterministic(self):
        trace = generate("mixed", seed=11)
        selftest.check_determinism(trace)

    def test_summary_is_json_serializable(self):
        run = run_trace(generate("build", seed=2), Policy())
        payload = json.loads(to_json(run))
        self.assertIn("summary", payload)
        self.assertIn("migrations", payload)
        self.assertEqual(payload["trace"], "build")

    def test_percentile_edges(self):
        self.assertEqual(percentile([], 0.5), 0.0)
        self.assertEqual(percentile([4.0], 0.95), 4.0)
        self.assertAlmostEqual(percentile([0.0, 10.0], 0.5), 5.0)
        self.assertAlmostEqual(percentile([0.0, 10.0], 0.0), 0.0)
        self.assertAlmostEqual(percentile([0.0, 10.0], 1.0), 10.0)

    def test_metrics_totals_match_records(self):
        run = run_trace(generate("mixed", seed=8), Policy())
        m = run.metrics
        self.assertEqual(m.total_reads, len(m.reads))
        self.assertEqual(
            m.role_count(ROLE_SRC_COPYING)
            + m.role_count(ROLE_DST_PUBLISHED)
            + m.role_count(ROLE_STALE_SRC)
            + sum(1 for r in m.reads if r.role == "steady"),
            len(m.reads),
        )
        self.assertAlmostEqual(m.total_wait, sum(r.wait for r in m.reads))


class TestReport(unittest.TestCase):
    def test_render_run_contains_the_promised_sections(self):
        run = run_trace(generate("mixed", seed=4), Policy(), label="mixed")
        text = render_run(run)
        for phrase in ("where a reader got its bytes", "in-flight ledger",
                       "src copy, migration copying", "stale src, draining readers"):
            self.assertIn(phrase, text)

    def test_compare_renders_all_labels(self):
        trace = generate("build", seed=1)
        runs = [run_trace(trace, preset(n), label=n) for n in ("balanced", "lazy")]
        text = render_compare(runs)
        self.assertIn("balanced", text)
        self.assertIn("lazy", text)
        for name in ("migration bytes", "total read wait", "peak double copy"):
            self.assertIn(name, text)

    def test_heat_comparison_is_self_consistent(self):
        text = compare_heat_rule(generate("single-rule-trap", seed=7), Policy())
        self.assertIn("tiered", text)
        self.assertIn("uniform", text)

    def test_human_bytes(self):
        self.assertEqual(human_bytes(512), "512 B")
        self.assertTrue(human_bytes(1536).endswith("KiB"))
        self.assertTrue(human_bytes(5 * MIB).endswith("MiB"))


class TestPolicies(unittest.TestCase):
    def test_policy_validation(self):
        with self.assertRaises(ValueError):
            Policy(heat_mode="magic")
        with self.assertRaises(ValueError):
            Policy(demote_watermark=1.5)
        with self.assertRaises(ValueError):
            Policy(reserve_bytes=-1)
        with self.assertRaises(ValueError):
            Policy(max_parallel=0)

    def test_presets_are_valid(self):
        for name, p in PRESETS.items():
            self.assertIsInstance(p, Policy, name)

    def test_with_overrides_does_not_mutate(self):
        base = Policy()
        derived = base.with_overrides(tier0_capacity=1)
        self.assertEqual(base.tier0_capacity, 64 * MIB)
        self.assertEqual(derived.tier0_capacity, 1)
        self.assertEqual(derived.effective_reserve, 0)

    def test_profiles_only_touch_speed_fields(self):
        for name, values in profile("loaded-nas").items():
            self.assertTrue(name.endswith("_bps") or "latency" in name, name)

    def test_unknown_preset_and_profile(self):
        with self.assertRaises(KeyError):
            preset("nope")
        with self.assertRaises(KeyError):
            profile("nope")


class TestSelftest(unittest.TestCase):
    def test_all_selftest_checks_pass(self):
        self.assertEqual(selftest.run_selftest(verbose=False), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
