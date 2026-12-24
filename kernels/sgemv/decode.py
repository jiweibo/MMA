"""Run from the repo root with python -m kernels.sgemv.decode --help."""

import argparse
import importlib.metadata
import json
import math
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path

from . import decode_ops as ops
from .qwen35 import REVISION, comparison, estimate, projections, traffic, use_bf16

PROFILES = {"h20": (9, 0), "6000d": (12, 0)}


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true", help="offline shapes and theory only")
    p.add_argument("--profile", required=True, choices=PROFILES)
    p.add_argument("--layout", choices=["split", "fused"], default="fused")
    p.add_argument("--batches", nargs="+", type=positive, default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--backends", nargs="+", choices=ops.BACKENDS,
                   default=["mm", "scaled", "scaled_fast", "cutlass"])
    p.add_argument("--cache", nargs="+", choices=["hot", "cold"], default=["hot", "cold"])
    p.add_argument("--scope", choices=["core", "dynamic"], default="core")
    p.add_argument("--keep-head", action="store_true", help="BF16 mm for lm_head")
    p.add_argument("--keep-ba", action="store_true", help="BF16 mm for small GDN b/a")
    p.add_argument("--only", nargs="+", help="subset of projection names for smoke tests")
    p.add_argument("--context", type=int, default=8192, help="previous tokens per sequence")
    p.add_argument("--state-bytes", type=int, choices=[2, 4], default=4)
    p.add_argument("--peak-gbs", type=float, help="decimal memory bandwidth, GB/s")
    p.add_argument("--peak-tflops", nargs="+", metavar="DTYPE=VALUE",
                   help="optional dense TFLOP/s per active precision, requires --peak-gbs")
    p.add_argument("--decode-us", type=float, help="observed whole batch step time")
    p.add_argument("--evict-mib", type=positive, default=256)
    p.add_argument("--timing", choices=["graph", "eager"], default="graph")
    p.add_argument("--warmup", type=positive, default=10)
    p.add_argument("--samples", type=positive, default=50)
    p.add_argument("--seed", type=int, default=35)
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    for key in ("batches", "backends", "cache", "only"):
        values = getattr(args, key)
        if values and len(set(values)) != len(values):
            p.error(f"duplicate --{key}")
    names = [part.name for part in projections(args.layout)]
    if args.only and not set(args.only).issubset(names):
        p.error(f"--only must be selected from {names}")
    if not 0 <= args.context < 262144:
        p.error("context must be in [0, 262144)")
    for v in [args.peak_gbs, args.decode_us]:
        if v is not None and not (math.isfinite(v) and v > 0):
            p.error("bandwidth and latency must be positive and finite")
    if args.peak_tflops:
        if not args.peak_gbs:
            p.error("--peak-tflops requires --peak-gbs")
        rates = {}
        for pair in args.peak_tflops:
            fmt, _, value = pair.partition("=")
            try:
                rate = float(value)
            except ValueError:
                p.error("expected --peak-tflops bf16=VALUE fp8=VALUE ...")
            if (fmt not in ops.BACKENDS.values() or fmt in rates
                    or not math.isfinite(rate) or rate <= 0):
                p.error(f"invalid or duplicate dense peak: {pair}")
            rates[fmt] = rate
        required = {ops.BACKENDS[b] for b in args.backends for m in args.batches
                    if not ops.unsupported(b, m, PROFILES[args.profile])}
        if args.keep_head or args.keep_ba:
            required.add("bf16")
        if required - rates.keys():
            p.error(f"missing dense TFLOP/s for {sorted(required - rates.keys())}")
        args.peak_tflops = rates
    if args.decode_us is not None and (
        args.plan or args.only or len(args.batches) != 1 or len(args.backends) != 1
        or args.cache != ["cold"] or args.scope != "dynamic" or not args.peak_gbs
        or ops.unsupported(args.backends[0], args.batches[0], PROFILES[args.profile])
    ):
        p.error("--decode-us requires a full dynamic run, one batch and backend, "
                "--cache cold and --peak-gbs")
    return args


def plan(args):
    parts = projections(args.layout)
    rows, bounds = [], []
    for batch, backend in product(args.batches, args.backends):
        dtype = ops.BACKENDS[backend]
        reason = ops.unsupported(backend, batch, PROFILES[args.profile])
        bound = estimate(parts, batch, dtype, args.context, None if reason else args.peak_gbs,
                         args.state_bytes, args.keep_head, args.keep_ba, args.peak_tflops)
        bounds.append(dict(backend=backend, unsupported=reason, **bound))
        for part, cache in product(parts, args.cache):
            if args.only and part.name not in args.only:
                continue
            op = "mm" if use_bf16(part, args.keep_head, args.keep_ba) else backend
            actual = ops.BACKENDS[op]
            row = dict(**asdict(part), batch=batch, backend=backend, operator=op,
                       dtype=actual, cache=cache, status="PLAN",
                       **traffic(part, batch, actual, args.scope))
            if reason:
                row.update(status="SKIP", reason=reason, skip_kind="unsupported")
            rows.append(row)
    return dict(schema_version=2, model="Qwen/Qwen3.5-0.8B", revision=REVISION,
                options={**vars(args), "output": str(args.output) if args.output else None},
                theory=bounds, rows=rows)


def device_info(t, args):
    if not t.cuda.is_available() or t.version.hip:
        raise RuntimeError("CUDA required, use --plan for offline analysis")
    props = t.cuda.get_device_properties(0)
    sm = t.cuda.get_device_capability(0)
    if sm != PROFILES[args.profile]:
        raise RuntimeError(f"{args.profile} expects {PROFILES[args.profile]}, got {sm}")
    l2 = getattr(props, "L2_cache_size", None) or getattr(props, "l2_cache_size", None)
    if "cold" in args.cache and args.evict_mib * 2**20 < 2 * (l2 or 128 * 2**20):
        raise RuntimeError("increase --evict-mib to at least twice L2 (256 if unknown)")
    try:
        fi = importlib.metadata.version("flashinfer-python")
    except importlib.metadata.PackageNotFoundError:
        fi = None
    return dict(gpu=props.name, capability=sm, l2_bytes=l2, torch=t.__version__,
                cuda=t.version.cuda, flashinfer=fi)


def benchmark(t, args, report):
    report["device"] = device_info(t, args)
    t.cuda.set_device(0)
    t.set_float32_matmul_precision("highest")
    stream = t.cuda.Stream()
    with t.no_grad(), t.cuda.stream(stream):
        eviction = None
        if "cold" in args.cache:
            # High entropy data avoids an easily compressible all-zero sweep.
            eviction = t.randint(0, 256, (args.evict_mib * 2**20,), dtype=t.uint8,
                                 device="cuda", generator=t.Generator(device="cuda").manual_seed(0))
        for i, part in enumerate(projections(args.layout)):
            group = [r for r in report["rows"] if r["name"] == part.name
                     and r["status"] == "PLAN"]
            if not group:
                continue
            gen = t.Generator(device="cuda")
            gen.manual_seed(args.seed + 2 * i)
            w = t.randn((part.n, part.k), device="cuda", dtype=t.bfloat16, generator=gen)
            for batch in args.batches:
                gen.manual_seed(args.seed + 2 * i + 1)
                x = t.randn((batch, part.k), device="cuda", dtype=t.bfloat16, generator=gen)
                reference = t.mm(x.float(), w.float().T)
                for row in group:
                    if row["batch"] != batch:
                        continue
                    run_case(t, row, x, w, reference, stream, eviction, args)
                    print(part.name, batch, row["backend"], row["cache"], row["status"],
                          row.get("reason", row.get("median_us", "")), file=sys.stderr)


def run_case(t, row, x, w, reference, stream, eviction, args):
    try:
        run, expected = ops.build(t, row["operator"], x, w, reference, args.scope)
        metrics = ops.measure(t, stream, run, expected, reference, row["cache"], eviction, args)
        us = metrics["median_us"]
        row.update(status="PASS", effective_gbs=row["logical_bytes"] / (1000 * us),
                   useful_tflops=2 * row["batch"] * row["n"] * row["k"] / (us * 1e6),
                   **metrics)
    except ImportError as exc:
        row.update(status="SKIP", skip_kind="dependency", reason=f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        row.update(status="FAIL", reason=f"{type(exc).__name__}: {exc}")


def compare(args, report):
    rows = report["rows"]
    baseline = {(r["batch"], r["name"], r["cache"]): r["median_us"] for r in rows
                if r["backend"] == "mm" and r["status"] == "PASS"}
    for row in rows:
        key = row["batch"], row["name"], row["cache"]
        if row["status"] == "PASS" and key in baseline:
            row["speedup_vs_mm"] = baseline[key] / row["median_us"]
    summaries = []
    for bound, cache in product(report["theory"], args.cache):
        batch, backend = bound["batch"], bound["backend"]
        group = [r for r in rows if (r["batch"], r["backend"], r["cache"])
                 == (batch, backend, cache)]
        delta = comparison(projections(args.layout), group, bound, args.decode_us)
        summaries.append(dict(batch=batch, backend=backend, cache=cache, **delta))
    mm = {(s["batch"], s["cache"]): s["linear_sum_us"] for s in summaries
          if s["backend"] == "mm" and "linear_sum_us" in s}
    for s in summaries:
        key = s["batch"], s["cache"]
        if key in mm and "linear_sum_us" in s:
            s["linear_speedup_vs_mm"] = mm[key] / s["linear_sum_us"]
    report["comparison"] = summaries


def main(argv=None):
    args = parse(argv)
    report = plan(args)
    status = 0
    if not args.plan:
        try:
            import torch
            benchmark(torch, args, report)
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            print(report["error"], file=sys.stderr)
            status = 1
        compare(args, report)
        if any(r["status"] in ("FAIL", "PLAN") for r in report["rows"]):
            status = 1
        elif (not any(r["status"] == "PASS" for r in report["rows"])
              or any(r.get("skip_kind") == "dependency" for r in report["rows"])):
            status = 2
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data, end="")
    return status


if __name__ == "__main__":
    sys.exit(main())
