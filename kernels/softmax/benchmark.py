#!/usr/bin/env python3
"""Correctness and performance comparison for BF16 Softmax kernel variants."""

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))

from common.benchmark import (
    effective_bandwidth_gbs,
    summarize,
    time_implementations,
    verify_case,
)

SUPPORTED_COLUMNS = (256, 512, 1024, 2048)
BACKENDS = ("cuda", "cute", "triton", "tilelang", "torch")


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
    if config.get("timing", "graph") not in ("graph", "eager"):
        raise ValueError("timing must be 'graph' or 'eager'")
    return config, path


def split_implementation(name):
    parts = name.split(".", 1)
    if len(parts) != 2 or parts[0] not in BACKENDS:
        raise ValueError(f"implementation must be <backend>.<variant>: {name}")
    return parts[0], parts[1]


def load_implementation(name, modules):
    backend, variant = split_implementation(name)
    if backend == "cuda":
        path = HERE.parent / "cuda" / "softmax.py"
        module_key = "cuda"
    else:
        path = HERE.parent / backend / f"{variant}.py"
        module_key = name

    if module_key in modules:
        return modules[module_key], variant if backend == "cuda" else None
    if not path.is_file():
        raise FileNotFoundError(f"Implementation {name} not found: {path}")
    spec = importlib.util.spec_from_file_location(f"softmax_{module_key.replace('.', '_')}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load implementation {name}: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "prepare", None)):
        raise TypeError(f"{path} must export prepare(x, y, stream_ptr)")
    modules[module_key] = module
    return module, variant if backend == "cuda" else None


def prepare_implementation(name, x, y, stream_ptr, modules):
    module, variant = load_implementation(name, modules)
    if variant is None:
        return module.prepare(x, y, stream_ptr)
    return module.prepare(x, y, stream_ptr, variant=variant)


def create_inputs(torch, shape, device, generator):
    rows, columns = shape
    x = torch.empty((rows, columns), device=device, dtype=torch.bfloat16)
    x.normal_(generator=generator)
    return x


def check_correctness(torch, x, outputs, runners, stream, config, generator):
    reports = {}
    rows = x.shape[0]
    if rows <= 32:
        x.fill_(17.0)
        reports["constant"] = verify_case(
            torch, "constant", x, outputs, runners, stream,
            config["atol"], config["rtol"], config["mass_atol"],
        )
        x.normal_(mean=-30.0, std=16.0, generator=generator)
        x[:, 0].fill_(60.0)
        x[::2, -1].fill_(61.0)
        reports["wide"] = verify_case(
            torch, "wide", x, outputs, runners, stream,
            config["atol"], config["rtol"], config["mass_atol"],
        )
    x.normal_(generator=generator)
    reports["random"] = verify_case(
        torch, "random", x, outputs, runners, stream,
        config["atol"], config["rtol"], config["mass_atol"],
    )
    return reports


def build_implementations(torch, names, shape, device, stream):
    """Compile/JIT selected implementations and run one launch to materialize JIT code."""
    modules = {}
    rows, columns = shape
    x = torch.randn((rows, columns), device=device, dtype=torch.bfloat16)
    outputs = {name: torch.empty_like(x) for name in names}
    for name in names:
        runner = prepare_implementation(name, x, outputs[name], stream.cuda_stream, modules)
        runner()
        stream.synchronize()
        print(f"  BUILD PASS {name} ({rows}x{columns})", flush=True)
    return modules


def run_profile_once(torch, name, shape, device):
    rows, columns = shape
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream), torch.inference_mode():
        modules = {}
        x = torch.randn((rows, columns), device=device, dtype=torch.bfloat16)
        y = torch.empty_like(x)
        runner = prepare_implementation(name, x, y, stream.cuda_stream, modules)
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

def collect_source_hashes(names, config_path):
    paths = {HERE, ROOT / "common" / "benchmark.py", Path(config_path).resolve()}
    for name in names:
        backend, variant = split_implementation(name)
        if backend == "cuda":
            paths.update({
                HERE.parent / "cuda" / "softmax.py",
                HERE.parent / "cuda" / f"{variant}.cu",
            })
        else:
            paths.add(HERE.parent / backend / f"{variant}.py")
    hashes = {}
    for path in sorted(paths):
        if path.is_file():
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def collect_toolchain(torch):
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }
    for package in ("nvidia-cutlass-dsl", "triton", "tilelang"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        versions["nvcc"] = subprocess.check_output(
            [os.environ.get("NVCC", "nvcc"), "--version"], text=True
        ).strip().splitlines()[-1]
    except (OSError, subprocess.CalledProcessError):
        versions["nvcc"] = None
    try:
        versions["git_commit"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        versions["git_commit"] = None
    return versions


def compare_results(names, samples, timing_modes, rows, columns):
    implementations = {}
    for name in names:
        round_samples = samples[name]
        round_medians = [statistics.median(values) for values in round_samples]
        stats = summarize([value for values in round_samples for value in values])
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
            "round_samples_us": round_samples,
            "summary": stats,
        }

    baseline = "torch.softmax" if "torch.softmax" in names else names[0]
    baseline_us = implementations[baseline]["summary"]["median_us"]
    for name in names:
        implementations[name]["speedup_vs_baseline"] = (
            baseline_us / implementations[name]["summary"]["median_us"]
        )
    return implementations, baseline


def save_results(config, config_path, device_info, names, results, csv_rows, torch):
    profile = os.environ.get("MMA_GPU_PROFILE", f"sm{device_info['compute_capability'][0]}{device_info['compute_capability'][1]}")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = (ROOT / config.get("output_dir", "kernels/softmax/results")).resolve()
    output_dir = output_root / profile / stamp
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": config.get("experiment", "bf16-softmax"),
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": device_info,
        "toolchain": collect_toolchain(torch),
        "source_sha256": collect_source_hashes(names, config_path),
        "config": config,
        "results": results,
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
    if diagnostics and results:
        primary = config.get("primary_shape", [4096, 1024])
        chosen = next((item for item in results if item["shape"] == primary), None)
        if chosen and "implementations" in chosen:
            values = {}
            for name, item in chosen["implementations"].items():
                values[f"{name}_latency_us"] = item["summary"]["median_us"]
                values[f"{name}_effective_bandwidth_gbs"] = item["summary"]["effective_bandwidth_gbs"]
                values[f"{name}_speedup_vs_baseline"] = item["speedup_vs_baseline"]
            Path(diagnostics, "metrics.json").write_text(json.dumps({
                "values": values,
                "conditions": {"profile": profile, "shape": primary, "dtype": "bf16"},
            }, indent=2), encoding="utf-8")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmark_config.json")
    parser.add_argument("--impl", "--only", dest="implementations", nargs="+",
                        help="e.g. cuda.softmax cuda.block_per_row cute.softmax")
    parser.add_argument("--shapes", nargs="+", type=parse_shape)
    parser.add_argument("--shape", type=parse_shape, help="single shape, mainly for NCU")
    parser.add_argument("--device", type=int)
    parser.add_argument("--build-only", action="store_true", help="compile/JIT and launch once; skip correctness/timing")
    parser.add_argument("--check-only", action="store_true", help="run correctness; skip timing")
    parser.add_argument("--profile-once", action="store_true", help="warm up, then expose one launch to NCU")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    names = args.implementations or config["implementations"]
    if not names or len(set(names)) != len(names):
        raise ValueError("implementation list must be non-empty and contain no duplicates")
    for name in names:
        split_implementation(name)
    shapes = args.shapes or ([args.shape] if args.shape else config["shapes"])
    shapes = [tuple(shape) for shape in shapes]
    if args.profile_once and (len(names) != 1 or len(shapes) != 1):
        raise ValueError("--profile-once requires exactly one implementation and one shape")
    if args.build_only and args.check_only:
        raise ValueError("--build-only and --check-only cannot be combined")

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
    props = torch.cuda.get_device_properties(device)
    device_info = {
        "name": props.name,
        "compute_capability": [major, minor],
        "index": device_index,
        "total_memory_bytes": int(props.total_memory),
    }
    print(
        f"{props.name} (sm_{major}{minor}), PyTorch {torch.__version__}, CUDA {torch.version.cuda}",
        flush=True,
    )

    if args.profile_once:
        run_profile_once(torch, names[0], shapes[0], device)
        return

    modules = {}
    stream = torch.cuda.Stream(device=device)
    generator = torch.Generator(device=device).manual_seed(int(config.get("seed", 2026)))
    all_results, csv_rows = [], []

    if args.build_only:
        with torch.cuda.stream(stream), torch.inference_mode():
            build_implementations(torch, names, shapes[0], device, stream)
        print("Build-only completed; correctness and timing were skipped.", flush=True)
        return

    with torch.cuda.stream(stream), torch.inference_mode():
        for rows, columns in shapes:
            print(f"\n{rows} x {columns} BF16", flush=True)
            x = create_inputs(torch, (rows, columns), device, generator)
            outputs = {name: torch.empty_like(x) for name in names}
            runners = {
                name: prepare_implementation(name, x, outputs[name], stream.cuda_stream, modules)
                for name in names
            }
            correctness = check_correctness(
                torch, x, outputs, runners, stream, config, generator
            )
            result = {"shape": [rows, columns], "correctness": correctness}

            if not args.check_only:
                samples, timing_modes = time_implementations(torch, runners, config, stream)
                implementations, baseline = compare_results(
                    names, samples, timing_modes, rows, columns
                )
                result["implementations"] = implementations
                result["baseline"] = baseline
                for name in names:
                    summary = implementations[name]["summary"]
                    print(
                        f"  {name:>22} {summary['median_us']:8.3f} us "
                        f"P95 {summary['p95_us']:8.3f} us "
                        f"MAD {summary['mad_us']:7.3f} us "
                        f"{summary['effective_bandwidth_gbs']:8.1f} GB/s "
                        f"{implementations[name]['speedup_vs_baseline']:.3f}x",
                        flush=True,
                    )
                    for round_index, values in enumerate(samples[name], 1):
                        for sample_index, latency_us in enumerate(values, 1):
                            csv_rows.append([
                                os.environ.get("MMA_GPU_PROFILE", f"sm{major}{minor}"),
                                rows, columns, name, round_index, sample_index,
                                latency_us, effective_bandwidth_gbs(rows, columns, latency_us),
                            ])
            all_results.append(result)

    save_results(config, config_path, device_info, names, all_results, csv_rows, torch)


if __name__ == "__main__":
    run()
