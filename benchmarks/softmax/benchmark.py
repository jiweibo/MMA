#!/usr/bin/env python3
"""Correctness and performance comparison for the BF16 Softmax implementations."""

import argparse
import csv
import datetime as dt
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve()
SUPPORTED_COLUMNS = (256, 512, 1024, 2048)


def parse_shape(text):
    try:
        rows, columns = (int(value) for value in text.lower().split("x", 1))
    except Exception as exc:
        raise argparse.ArgumentTypeError("shape must be MxN, e.g. 4096x1024") from exc
    if rows < 1 or columns not in SUPPORTED_COLUMNS or rows * columns > 2**31 - 1:
        raise argparse.ArgumentTypeError(
            f"M must be positive, N must be in {SUPPORTED_COLUMNS}, and M*N must fit int32"
        )
    return rows, columns


def percentile(values, p):
    values = sorted(float(value) for value in values)
    position = (len(values) - 1) * p / 100.0
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(values):
    med = statistics.median(values)
    return {
        "median_us": med,
        "mad_us": statistics.median(abs(float(value) - med) for value in values),
        "p50_us": percentile(values, 50),
        "p95_us": percentile(values, 95),
        "min_us": min(values),
        "max_us": max(values),
        "samples": len(values),
    }


def effective_bandwidth_gbs(rows, columns, latency_us):
    # One BF16 input read + one BF16 output write; this is logical traffic.
    logical_bytes = 4 * rows * columns
    return logical_bytes / (latency_us * 1000.0)


def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = path.resolve() if path.exists() else (HERE.parent / path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    required = ("implementations", "shapes", "warmup", "launches", "samples", "rounds")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("config is missing: " + ", ".join(missing))
    if not config["implementations"]:
        raise ValueError("config.implementations cannot be empty")
    for key in ("warmup", "launches", "samples", "rounds"):
        if int(config[key]) < 1:
            raise ValueError(f"config.{key} must be positive")
    return config, path


def load_implementation(name):
    if name not in ("cuda", "cute", "triton", "tilelang"):
        raise ValueError(f"unknown implementation: {name}")
    path = HERE.parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"softmax_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load implementation file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "prepare", None)):
        raise TypeError(f"{path} must export prepare(x, y, stream_ptr)")
    return module


def verify_case(torch, label, x, outputs, runners, stream, atol, rtol, mass_atol):
    reference = torch.softmax(x.float(), dim=-1).to(torch.bfloat16).float()
    reports = {}
    for name, output in outputs.items():
        output.fill_(float("nan"))
        runners[name]()
        stream.synchronize()
        actual = output.float()
        torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
        mass = actual.sum(dim=-1)
        torch.testing.assert_close(
            mass, torch.ones_like(mass), rtol=0, atol=mass_atol,
            msg=f"{name} {label}: row sums do not normalize to one",
        )
        reports[name] = {
            "max_abs_error": (actual - reference).abs().max().item(),
            "max_row_sum_error": (mass - 1).abs().max().item(),
            "passed": True,
        }
    names = list(outputs)
    if len(names) > 1:
        baseline = outputs[names[0]].float()
        for name in names[1:]:
            torch.testing.assert_close(
                outputs[name].float(), baseline, rtol=rtol, atol=atol,
                msg=f"{name} differs from baseline {names[0]} for {label}",
            )
    summary = " ".join(
        f"{name}:max_abs={item['max_abs_error']:.3g},mass={item['max_row_sum_error']:.3g}"
        for name, item in reports.items()
    )
    print(f"  PASS {label}: {summary}", flush=True)
    return reports


def prepare_workload(torch, run, config, stream):
    launches = int(config["launches"])
    def launch_many():
        for _ in range(launches):
            run()

    if config.get("timing", "graph") == "eager":
        return launch_many, "eager"
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch_many()
        return graph.replay, "cuda_graph"
    except Exception as exc:
        print(f"  CUDA Graph capture unavailable; using eager timing: {exc}", flush=True)
        return launch_many, "eager_fallback"


def time_implementations(torch, runners, config, stream):
    names = list(runners)
    workloads = {}
    timing_modes = {}
    for name, run in runners.items():
        for _ in range(int(config["warmup"])):
            run()
        stream.synchronize()
        workloads[name], timing_modes[name] = prepare_workload(torch, run, config, stream)
        if timing_modes[name] == "cuda_graph":
            for _ in range(2):
                workloads[name]()
            stream.synchronize()

    samples_by_name = {name: [] for name in names}
    for round_index in range(int(config["rounds"])):
        order = names if round_index % 2 == 0 else list(reversed(names))
        for name in order:
            sample_values = []
            for _ in range(int(config["samples"])):
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                workloads[name]()
                stop.record(stream)
                stop.synchronize()
                # CUDA Event reports milliseconds; normalize by launches/sample.
                sample_values.append(
                    start.elapsed_time(stop) * 1000.0 / int(config["launches"])
                )
            samples_by_name[name].append(sample_values)
    return samples_by_name, timing_modes


def run_profile_once(torch, name, shape, device):
    rows, columns = shape
    stream = torch.cuda.Stream(device=device)
    module = load_implementation(name)
    with torch.cuda.stream(stream), torch.inference_mode():
        x = torch.randn((rows, columns), device=device, dtype=torch.bfloat16)
        y = torch.empty_like(x)
        runner = module.prepare(x, y, stream.cuda_stream)
        for _ in range(5):
            runner()
        stream.synchronize()
        print(f"NCU capture: {name}, shape={rows}x{columns}", flush=True)
        torch.cuda.profiler.start()
        try:
            runner()
            stream.synchronize()
        finally:
            torch.cuda.profiler.stop()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--only", nargs="+", help="implementations: cuda cute triton tilelang")
    parser.add_argument("--shapes", nargs="+", type=parse_shape)
    parser.add_argument("--shape", type=parse_shape, help="single shape, mainly for NCU")
    parser.add_argument("--device", type=int)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--profile-once", action="store_true", help="warm up, then expose one launch to NCU")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    names = args.only or config["implementations"]
    if len(set(names)) != len(names):
        raise ValueError("implementation names must be unique")
    shapes = args.shapes or ([args.shape] if args.shape else config["shapes"])
    shapes = [tuple(shape) for shape in shapes]
    if args.profile_once and len(names) != 1:
        raise ValueError("--profile-once requires exactly one implementation")
    if args.profile_once and len(shapes) != 1:
        raise ValueError("--profile-once requires exactly one shape")

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Install a CUDA-enabled PyTorch build before running the benchmark.") from exc
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires an NVIDIA GPU and CUDA-enabled PyTorch.")
    device_index = config.get("device", 0) if args.device is None else args.device
    if device_index < 0 or device_index >= torch.cuda.device_count():
        raise SystemExit(f"CUDA device index {device_index} is out of range.")
    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    major, minor = torch.cuda.get_device_capability(device)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    os.environ.setdefault("CUTE_DSL_ARCH", f"sm_{major}{minor}")
    profile = os.environ.get("MMA_GPU_PROFILE", f"sm{major}{minor}")
    props = torch.cuda.get_device_properties(device)
    print(
        f"{props.name} ({profile}, sm_{major}{minor}), PyTorch {torch.__version__}, "
        f"CUDA {torch.version.cuda}",
        flush=True,
    )

    if args.profile_once:
        run_profile_once(torch, names[0], shapes[0], device)
        return

    modules = {name: load_implementation(name) for name in names}
    stream = torch.cuda.Stream(device=device)
    generator = torch.Generator(device=device).manual_seed(int(config.get("seed", 2026)))
    all_results = []
    csv_rows = []

    with torch.cuda.stream(stream), torch.inference_mode():
        for rows, columns in shapes:
            print(f"\n{rows} x {columns} BF16", flush=True)
            x = torch.empty((rows, columns), device=device, dtype=torch.bfloat16)
            outputs = {name: torch.empty_like(x) for name in names}
            runners = {
                name: modules[name].prepare(x, outputs[name], stream.cuda_stream)
                for name in names
            }
            correctness = {}
            if rows <= 32:
                x.fill_(17.0)
                correctness["constant"] = verify_case(
                    torch, "constant", x, outputs, runners, stream,
                    config["atol"], config["rtol"], config["mass_atol"],
                )
                x.normal_(mean=-30.0, std=16.0, generator=generator)
                x[:, 0].fill_(60.0)
                x[::2, -1].fill_(61.0)
                correctness["wide"] = verify_case(
                    torch, "wide", x, outputs, runners, stream,
                    config["atol"], config["rtol"], config["mass_atol"],
                )
            x.normal_(generator=generator)
            correctness["random"] = verify_case(
                torch, "random", x, outputs, runners, stream,
                config["atol"], config["rtol"], config["mass_atol"],
            )

            result = {"shape": [rows, columns], "correctness": correctness}
            if not args.check_only:
                samples, timing_modes = time_implementations(torch, runners, config, stream)
                implementations = {}
                for name in names:
                    flat = [value for round_values in samples[name] for value in round_values]
                    round_medians = [statistics.median(values) for values in samples[name]]
                    stats = summarize(flat)
                    stats["median_us"] = statistics.median(round_medians)
                    stats["mad_us"] = statistics.median(
                        abs(value - stats["median_us"]) for value in round_medians
                    )
                    stats["round_medians_us"] = round_medians
                    stats["effective_bandwidth_gbs"] = effective_bandwidth_gbs(
                        rows, columns, stats["median_us"]
                    )
                    implementations[name] = {
                        "timing": timing_modes[name],
                        "round_samples_us": samples[name],
                        "summary": stats,
                    }
                    for round_index, values in enumerate(samples[name], 1):
                        for sample_index, latency_us in enumerate(values, 1):
                            csv_rows.append([
                                profile, rows, columns, name, round_index, sample_index,
                                latency_us, effective_bandwidth_gbs(rows, columns, latency_us),
                            ])
                baseline = names[0]
                baseline_us = implementations[baseline]["summary"]["median_us"]
                for name in names:
                    implementations[name]["speedup_vs_baseline"] = (
                        baseline_us / implementations[name]["summary"]["median_us"]
                    )
                result["implementations"] = implementations
                result["baseline"] = baseline
                for name in names:
                    summary = implementations[name]["summary"]
                    print(
                        f"  {name:>8} P50 {summary['p50_us']:8.3f} us "
                        f"P95 {summary['p95_us']:8.3f} us "
                        f"median {summary['median_us']:8.3f} us "
                        f"MAD {summary['mad_us']:7.3f} us "
                        f"effective {summary['effective_bandwidth_gbs']:8.1f} GB/s "
                        f"speedup {implementations[name]['speedup_vs_baseline']:.3f}x",
                        flush=True,
                    )
            all_results.append(result)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = (ROOT / config.get("output_dir", "benchmarks/softmax/results")).resolve()
    output_dir = output_root / profile / stamp
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": config.get("experiment", "bf16-softmax"),
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": props.name,
        "compute_capability": [major, minor],
        "profile": profile,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "config": config,
        "results": all_results,
        "note": "All latency and bandwidth values are measured on this run; no synthetic performance data is added.",
    }
    (output_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if csv_rows:
        with (output_dir / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "profile", "m", "n", "implementation", "round", "sample",
                "latency_us", "effective_bandwidth_gbs",
            ])
            writer.writerows(csv_rows)
    print(f"\nResults: {output_dir}", flush=True)

    diagnostics = os.environ.get("RUNRELAY_DIAGNOSTICS_DIR")
    if diagnostics and not args.check_only:
        primary = config.get("primary_shape", [4096, 1024])
        chosen = next((item for item in all_results if item["shape"] == primary), None)
        if chosen is not None:
            values = {}
            for name, item in chosen["implementations"].items():
                values[f"{name}_latency_us"] = item["summary"]["median_us"]
                values[f"{name}_effective_bandwidth_gbs"] = item["summary"]["effective_bandwidth_gbs"]
                values[f"{name}_speedup_vs_baseline"] = item["speedup_vs_baseline"]
            Path(diagnostics, "metrics.json").write_text(json.dumps({
                "values": values,
                "conditions": {"profile": profile, "shape": primary, "dtype": "bf16"},
            }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
