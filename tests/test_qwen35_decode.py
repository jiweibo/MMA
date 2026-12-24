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
            ("nvfp4", 16384 + 512 + 2048 + 64 + 4 + 64, 16384 + 2048 + 2048 + 4 + 64),
        ]:
            for scope, expected in [("core", core), ("dynamic", dynamic)]:
                self.assertEqual(model.traffic(p, 1, dtype, scope)["logical_bytes"], expected)

    def test_padding_is_not_useful_traffic(self):
        p = model.Projection("gdn_ba", 32, 1024, 18)
        core = model.traffic(p, 1, "nvfp4", "core")
        self.assertEqual(core["operand_storage_bytes"], 33348)
        self.assertEqual(core["logical_bytes"], 19076)
        self.assertEqual(core["weight_padding_bytes"], 96 * 64)
        self.assertEqual(core["input_padding_bytes"], 127 * 64)
        dyn = model.traffic(p, 1, "nvfp4", "dynamic")
        self.assertEqual(dyn["input_padding_bytes"], 0)
        self.assertEqual(dyn["logical_bytes"], 20548)
        for layout in ("split", "fused"):
            parts = model.projections(layout)
            bound = model.estimate(parts, 1, "nvfp4", 0, None, 4, False)
            padding = sum(model.traffic(part, 1, "nvfp4", "core")["weight_padding_bytes"]
                          * part.calls for part in parts)
            self.assertEqual(bound["weights_storage_bytes"] - bound["weights_bytes"], padding)
            self.assertEqual(bound["weights_bytes"],
                             751894528 * 9 // 16 + 4 * sum(p.calls for p in parts))

    def test_mixed_compute_bound_and_batch_units(self):
        parts = model.projections("fused")
        # Synthetic unit conversions only, not a hardware specification.
        rates = {"bf16": 1, "fp8": 2}
        result = model.estimate(parts, 8, "fp8", 0, 1000, 4, True, peak_tflops=rates)
        head = 248320 * 1024 * 16
        rest = (751894528 - 248320 * 1024) * 16
        self.assertEqual(result["linear_flops"], {"bf16": head, "fp8": rest})
        compute = head / 1e6 + rest / 2e6
        self.assertEqual(result["decode_floor_us"], compute)
        self.assertAlmostEqual(result["ceiling_tokens_s"], 8e6 / compute)
        result = model.estimate(parts, 8, "fp8", 8192, 1, 4, True, peak_tflops=rates)
        self.assertEqual(result["decode_floor_us"], result["bandwidth_floor_us"])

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
        self.assertEqual(full["decode_bytes"], 562692556)
        self.assertAlmostEqual(full["decode_floor_us"], 562.692556)
        self.assertAlmostEqual(full["ceiling_tokens_s"], 1e12 / 562692556)
        self.assertEqual(mixed["head_bytes"], 508559360)
        self.assertEqual(mixed["decode_bytes"], 928219592)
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

    def test_peak_inputs_and_skipped_hardware(self):
        for params in [
            ("--peak-tflops", "fp8=1"),
            ("--peak-gbs", "1", "--peak-tflops", "fp8=1", "--keep-head"),
            ("--peak-gbs", "1", "--peak-tflops", "fp8=nan"),
            ("--peak-gbs", "1", "--peak-tflops", "fp8=1", "fp8=2"),
        ]:
            with self.subTest(params=params), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    options("--backends", "scaled", *params)
        args = decode.parse(["--profile", "h20", "--peak-gbs", "1", "--peak-tflops",
                             "bf16=1", "fp8=2", "--batches", "1"])
        report = decode.plan(args)
        self.assertNotIn("ceiling_tokens_s", report["theory"][-1])
        for row in report["rows"]:
            if row["status"] == "PLAN":
                row.update(status="PASS", median_us=1)
        decode.compare(args, report)
        self.assertNotIn("linear_over_weights_floor", report["comparison"][0])
        self.assertIn("linear_over_weights_floor", report["comparison"][1])

    def test_effective_bandwidth_uses_logical_bytes(self):
        args = options("--backends", "cutlass", "--only", "gdn_ba")
        row = decode.plan(args)["rows"][0]
        with (patch.object(ops, "build", return_value=(None, None)),
              patch.object(ops, "measure", return_value={"median_us": 2})):
            decode.run_case(None, row, None, None, None, None, None, args)
        self.assertEqual(row["effective_gbs"], 19076 / 2000)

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

    def test_one_bad_logit_is_not_hidden_by_global_norm(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional numpy check")

        class Tensor(np.ndarray):
            def float(self):
                return self

            def norm(self):
                return np.asarray(np.linalg.norm(self)).view(Tensor)

            def clamp_min(self, value):
                return np.maximum(self, value)

            def square(self):
                return self * self

            def mean(self, dim, keepdim):
                return super().mean(axis=dim, keepdims=keepdim)

            def sqrt(self):
                return np.sqrt(self)

            def abs(self):
                return np.abs(self)

            def amax(self):
                return self.max()

        ref = np.ones((1, model.VOCAB), dtype=np.float32).view(Tensor)
        t = SimpleNamespace(bfloat16=ref.dtype)
        out = ref.copy()
        out[0, 0] = 0
        self.assertLess(np.linalg.norm(out - ref) / np.linalg.norm(ref), 0.01)
        with self.assertRaisesRegex(ValueError, "elementwise"):
            ops.verify(t, out, ref, ref)
        self.assertEqual(ops.verify(t, ref, ref, ref)["kernel_max_error_ratio"], 0)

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

    def test_fp4_rejects_incomplete_storage_before_gemm(self):
        x, fi = MagicMock(), MagicMock()
        x.shape = (1, 1024)
        data, scales = Mock(), Mock()
        data.shape = (1, 512)
        data.element_size.return_value = scales.element_size.return_value = 1
        fi.nvfp4_quantize.return_value = data, scales
        scales.numel.return_value = 64
        with self.assertRaisesRegex(ValueError, "scale storage"):
            ops.nvfp4(fi, x, {})
        scales.numel.return_value = 8192
        ops.nvfp4(fi, x, {})
        scales.reshape.assert_called_once_with(-1, 64)
        self.assertFalse(fi.nvfp4_quantize.call_args.kwargs["do_shuffle"])

    def test_fp4_operands_and_dynamic_alpha(self):
        x, w, a, b, sa, sb, ga, gb, fresh, sf, gain = [MagicMock() for _ in range(11)]
        fi = SimpleNamespace(nvfp4_quantize=lambda x, nvfp4_4over6=True: None, mm_fp4=Mock())
        packed = [(a, sa, ga), (b, sb, gb), (fresh, sf, gain)]
        with (patch.dict("sys.modules", {"flashinfer": fi}),
              patch.object(ops, "unpack", return_value=MagicMock()),
              patch.object(ops, "nvfp4", side_effect=packed) as quant):
            run, _ = ops.build(MagicMock(), "cutlass", x, w, None, "dynamic")
            run()
            self.assertEqual(quant.call_count, 3)
            quant.assert_called_with(fi, x, {"nvfp4_4over6": None})
            fi.mm_fp4.assert_called_once_with(
                fresh, b.T, sf, sb.T, (gain * gb).reciprocal(),
                out_dtype=unittest.mock.ANY, block_size=16, use_nvfp4=True, backend="cutlass",
            )

    def test_graph_events_inside_capture(self):
        for cache in ("cold", "hot"):
            t, graph, stream, eviction, output = [Mock() for _ in range(5)]
            log = []
            t.cuda.CUDAGraph.return_value = graph
            t.cuda.graph = Mock(return_value=contextlib.nullcontext())
            start, stop = Mock(), Mock()
            t.cuda.Event.side_effect = [start, stop]
            start.record.side_effect = lambda s: log.append("start")
            stop.record.side_effect = lambda s: log.append("stop")
            start.elapsed_time.return_value = .002
            graph.replay.side_effect = lambda: log.append("replay")
            eviction.add_.side_effect = lambda n: log.append("evict")
            output.fill_.side_effect = lambda v: log.append("poison")
            args = SimpleNamespace(timing="graph", warmup=1, samples=2)

            def run():
                log.append("run")
                return output

            with patch.object(ops, "verify", return_value={}):
                ops.measure(t, stream, run, None, None, cache, eviction, args)
            self.assertEqual(log, ["run", "evict" if cache == "cold" else "run",
                                   "start", "run", "stop", "poison", "replay",
                                   "replay", "replay"])
            self.assertEqual(t.cuda.Event.call_count, 2)
            for call in t.cuda.Event.call_args_list:
                self.assertTrue(call.kwargs["external"])

    def test_invalid_duration_fails_locally(self):
        t = Mock()
        t.cuda.Event.return_value.elapsed_time.return_value = float("nan")
        args = SimpleNamespace(timing="eager", warmup=1, samples=1)
        with patch.object(ops, "verify", return_value={}):
            with self.assertRaisesRegex(ValueError, "duration"):
                ops.measure(t, Mock(), Mock(), None, None, "cold", Mock(), args)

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
