"""Offline contracts. No torch import, CUDA initialization or model downloads."""

import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from kernels.sgemv import decode, decode_ops as ops, qwen35 as model


def options(*extra):
    return decode.parse(["--profile", "6000d", "--batches", "1", *extra])


class ModelTests(unittest.TestCase):
    def test_official_shapes(self):
        split = {p.name: (p.n, p.k, p.calls) for p in model.projections("split")}
        self.assertEqual(split, {
            "mlp_gate_or_up": (3584, 1024, 48), "mlp_down": (1024, 3584, 24),
            "gdn_qkv": (6144, 1024, 18), "gdn_z": (2048, 1024, 18),
            "gdn_b_or_a": (16, 1024, 36), "gdn_out": (1024, 2048, 18),
            "attn_q_gate": (4096, 1024, 6), "attn_k_or_v": (512, 1024, 12),
            "attn_out": (1024, 2048, 6), "lm_head": (248320, 1024, 1),
        })

    def test_fusion_preserves_weight_count(self):
        for layout, calls in [("split", 187), ("fused", 115)]:
            parts = model.projections(layout)
            self.assertEqual(sum(p.calls for p in parts), calls)
            self.assertEqual(sum(p.calls * p.n * p.k for p in parts), 751894528)
        self.assertEqual([p.n for p in parts[:4]], [7168, 5120, 8192, 32])

    def test_scale_padding(self):
        self.assertEqual(model.storage(1, 1024, "nvfp4"), (512, 8192))
        self.assertEqual(model.storage(129, 80, "nvfp4"), (5160, 2048))
        with self.assertRaises(ValueError):
            model.storage(4, 15, "nvfp4")

    def test_scale_order_across_tile_boundary(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional numpy check")

        class Scales(np.ndarray):
            permute = np.ndarray.transpose

        packed = np.arange(256 * 64).view(Scales)
        row, col = np.indices((129, 64))
        # Independent index formula for [128 rows, 4 groups] tiled scales.
        offset = (row // 128 * 16 + col // 4) * 512
        offset += (row % 32) * 16 + (row % 128 // 32) * 4 + col % 4
        np.testing.assert_array_equal(ops.linear_scales(packed, 129, 1024), offset)

    def test_logical_bytes(self):
        p = model.Projection("test", 32, 1024, 18)
        for dtype, core, dynamic in [
            ("bf16", 65536 + 2048 + 64, 65536 + 2048 + 64),
            ("fp8", 32768 + 1024 + 8 + 64, 32768 + 2048 + 4 + 64),
            ("nvfp4", 16384 + 512 + 16384 + 4 + 64, 16384 + 2048 + 8192 + 4 + 64),
        ]:
            for scope, expected in [("core", core), ("dynamic", dynamic)]:
                self.assertEqual(model.traffic(p, 1, dtype, scope)["logical_bytes"], expected)

    def test_state_reads_and_writes(self):
        self.assertEqual(model.state_bytes(1, 8192, 4), {
            "kv_bytes": 100675584, "recurrent_bytes": 37748736, "conv_bytes": 1327104,
        })
        for key, value in model.state_bytes(1, 0, 2).items():
            self.assertEqual(model.state_bytes(3, 0, 2)[key], 3 * value)

    def test_bandwidth_units_and_mixed_policy(self):
        parts = model.projections("fused")
        full = model.estimate(parts, 1, "nvfp4", 8192, 1000, 4, False)
        mixed = model.estimate(parts, 1, "nvfp4", 8192, 1000, 4, True)
        self.assertEqual(full["decode_bytes"], 562803148)
        self.assertAlmostEqual(full["decode_floor_us"], 562.803148)
        self.assertAlmostEqual(full["ceiling_tokens_s"], 1e12 / 562803148)
        self.assertEqual(mixed["head_bytes"], 508559360)
        self.assertEqual(mixed["decode_bytes"], 928330184)
        self.assertNotIn("decode_floor_us", model.estimate(parts, 1, "fp8", 0, None, 4, False))


class RunnerTests(unittest.TestCase):
    def test_plan_without_torch(self):
        with patch.dict("sys.modules", {"torch": None, "flashinfer": None}):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(decode.main(["--profile", "h20", "--plan"]), 0)
        rows = json.loads(out.getvalue())["rows"]
        self.assertEqual(len(rows), 384)
        self.assertEqual(sum(r["status"] == "SKIP" for r in rows), 96)
        self.assertFalse(any("median_us" in r for r in rows))

    def test_capability_and_batch(self):
        self.assertTrue(ops.unsupported("mv", 2, (12, 0)))
        self.assertTrue(ops.unsupported("cudnn", 1, (9, 0)))
        self.assertFalse(ops.unsupported("cutlass", 1, (12, 0)))
        t = Mock()
        t.version.hip = None
        t.cuda.get_device_capability.return_value = (9, 0)
        with self.assertRaisesRegex(RuntimeError, "expects"):
            decode.device_info(t, options())

    def test_policy_ops(self):
        args = options("--keep-head", "--keep-ba", "--backends", "cutlass")
        rows = decode.plan(args)["rows"]
        self.assertEqual({r["name"] for r in rows if r["operator"] == "mm"},
                         {"lm_head", "gdn_ba"})
        size = sum((r["weight_bytes"] + r["weight_scale_bytes"] + r["alpha_bytes"])
                   * r["calls"] for r in rows if r["cache"] == "cold")
        self.assertEqual(size, decode.plan(args)["theory"][0]["weights_bytes"])

    def test_reject_ambiguous_or_invalid_args(self):
        for params in [("--samples", "0"), ("--batches", "1", "1"), ("--peak-gbs", "nan"),
                       ("--only", "gdn_z"), ("--decode-us", "123"), ("--context", "-1")]:
            with self.subTest(params=params), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    options(*params)

    def test_no_partial_projection_or_cross_cache_comparison(self):
        args = options("--backends", "mm", "scaled")
        report = decode.plan(args)
        for row in report["rows"]:
            us = 4 if row["backend"] == "mm" else 2
            row.update(status="PASS", median_us=us * (2 if row["cache"] == "cold" else 1))
        report["rows"][0]["status"] = "FAIL"
        decode.compare(args, report)
        hot_mm, cold_mm, hot_fp8, cold_fp8 = report["comparison"]
        self.assertNotIn("linear_sum_us", hot_mm)
        self.assertEqual(cold_mm["linear_sum_us"], 920)
        self.assertEqual(hot_fp8["linear_sum_us"], 230)
        self.assertEqual(cold_fp8["linear_sum_us"], 460)
        self.assertNotIn("speedup_vs_mm", report["rows"][16])
        self.assertEqual(report["rows"][17]["speedup_vs_mm"], 2)

    def test_observed_gap(self):
        args = options("--scope", "dynamic", "--cache", "cold", "--backends", "mm",
                       "--decode-us", "2000", "--peak-gbs", "1000")
        report = decode.plan(args)
        for row in report["rows"]:
            row.update(status="PASS", median_us=10)
        decode.compare(args, report)
        delta = report["comparison"][0]
        self.assertEqual(delta["observed_minus_linear_us"], 850)
        self.assertAlmostEqual(delta["ceiling_fraction"], 1643.54048 / 2000)

    def test_dependency_and_operator_failure_isolation(self):
        args = options("--backends", "mm")
        rows = decode.plan(args)["rows"]
        for row, error, expected in zip(rows, [ImportError(), RuntimeError()], ["SKIP", "FAIL"]):
            with patch.object(ops, "build", side_effect=error):
                decode.run_case(None, row, None, None, None, None, None, args)
            self.assertEqual(row["status"], expected)
            self.assertNotIn("median_us", row)

    def test_fp8_scope_and_accumulation(self):
        for scope, calls in [("core", 2), ("dynamic", 4)]:
            t, x, w = MagicMock(), MagicMock(), MagicMock()
            with patch.object(ops, "fp8", return_value=(MagicMock(), MagicMock())) as quant:
                run, _ = ops.build(t, "scaled_fast", x, w, None, scope)
                run()
                run()
                self.assertEqual(quant.call_count, calls)
                self.assertIs(quant.call_args_list[1].args[1], w)
                self.assertTrue(t._scaled_mm.call_args.kwargs["use_fast_accum"])

    def test_wrong_shape_and_nan_rejected(self):
        t, out, ref = MagicMock(), MagicMock(), MagicMock()
        out.dtype = t.bfloat16
        out.shape, ref.shape = (1, 16), (1, 32)
        with self.assertRaisesRegex(ValueError, "unexpected output"):
            ops.verify(t, out, ref, ref)
        out.shape = ref.shape
        error = (out.float() - ref).norm() / ref.norm().clamp_min(1e-12)
        error.item.return_value = float("nan")
        with self.assertRaisesRegex(ValueError, "relative L2"):
            ops.verify(t, out, ref, ref)

    def test_event_boundaries(self):
        for cache, prefix in [("cold", "evict"), ("hot", "run")]:
            log = []
            event = Mock()
            event.record.side_effect = lambda stream: log.append("record")
            event.elapsed_time.return_value = 0.002
            t = Mock()
            t.cuda.Event.return_value = event
            eviction = Mock()
            eviction.add_.side_effect = lambda n: log.append("evict")
            args = SimpleNamespace(timing="eager", warmup=1, samples=3)
            with patch.object(ops, "verify", return_value={}):
                result = ops.measure(t, Mock(), lambda: log.append("run"),
                                     None, None, cache, eviction, args)
            self.assertEqual(log[-12:], [prefix, "record", "run", "record"] * 3)
            self.assertEqual(result["median_us"], 2)

    def test_graph_failure_never_falls_back(self):
        t = Mock()
        t.cuda.graph.side_effect = RuntimeError("capture")
        args = SimpleNamespace(timing="graph", warmup=1, samples=3)
        with patch.object(ops, "verify", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph capture failed"):
                ops.measure(t, Mock(), Mock(), None, None, "cold", Mock(), args)


if __name__ == "__main__":
    unittest.main()
