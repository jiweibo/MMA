import csv
import datetime as dt
import json
import os
import platform
import subprocess
import time
from pathlib import Path

from .adapters import load_backend
from .metrics import effective_bandwidth_gbs
from .stats import summarize

def _gpu_info(torch, hardware):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    idx = torch.cuda.current_device()
    p = torch.cuda.get_device_properties(idx)
    cc = list(torch.cuda.get_device_capability(idx))
    if cc != hardware["expected_compute_capability"]:
        msg = f"expected CC {hardware['expected_compute_capability']}, detected {cc}"
        if hardware.get("strict_device_match", False):
            raise RuntimeError(msg)
        print("WARNING:", msg)
    return {"name": p.name, "capability": cc, "total_memory": int(p.total_memory),
            "device_index": idx, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "python": platform.python_version(), "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES")}

def _call(backend, x, out):
    y = backend(x, out)
    return out if y is None else y

def _correctness(torch, backend, x, out, atol, rtol):
    t0 = time.perf_counter()
    y = _call(backend, x, out)
    torch.cuda.synchronize()
    first_call_ms = (time.perf_counter() - t0) * 1000
    ref = torch.softmax(x.float(), dim=-1).to(torch.bfloat16)
    torch.testing.assert_close(y, ref, atol=atol, rtol=rtol)
    if y.dtype != torch.bfloat16 or tuple(y.shape) != tuple(x.shape):
        raise AssertionError(f"{backend.name}: output shape/dtype mismatch")
    if not torch.isfinite(y.float()).all().item():
        raise AssertionError(f"{backend.name}: non-finite output")
    return {"passed": True, "first_call_sync_ms": first_call_ms,
            "max_abs_error": (y.float() - ref.float()).abs().max().item(),
            "max_row_sum_error": (y.float().sum(-1) - 1).abs().max().item()}

def _time(torch, backend, x, out, cfg):
    for _ in range(cfg["warmup"]):
        _call(backend, x, out)
    torch.cuda.synchronize()
    use_graph = cfg.get("use_cuda_graph", True)
    if use_graph:
        try:
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _call(backend, x, out)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                for _ in range(cfg["graph_repeats"]):
                    _call(backend, x, out)
            for _ in range(2):
                graph.replay()
            torch.cuda.synchronize()
            vals = []
            for _ in range(cfg["samples"]):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graph.replay(); b.record(); b.synchronize()
                vals.append(a.elapsed_time(b) / cfg["graph_repeats"])
            return vals, "cuda_graph+cuda_event"
        except Exception as exc:
            graph_error = str(exc)
    else:
        graph_error = None
    vals = []
    for _ in range(cfg["samples"]):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(cfg["graph_repeats"]):
            _call(backend, x, out)
        b.record(); b.synchronize()
        vals.append(a.elapsed_time(b) / cfg["graph_repeats"])
    return vals, "cuda_event_loop_fallback" if use_graph else "cuda_event_loop"

def run(config, config_path, repo_root):
    import torch
    device = _gpu_info(torch, config["hardware"])
    cfg = config["benchmark"]
    backends = {name: load_backend(name, config["backends"][name], repo_root,
                                   config["hardware"]["cuda_arch"])
                for name in ("cute_dsl", "cuda_cpp")}
    all_results = []
    for shape in cfg["shapes"]:
        m, n = shape["m"], shape["n"]
        torch.manual_seed(cfg.get("seed", 20261212) + m * 101 + n)
        x = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(x)
        correctness = {k: _correctness(torch, b, x, out, cfg["atol"], cfg["rtol"])
                       for k, b in backends.items()}
        rounds = {k: [] for k in backends}
        modes = {}
        for r in range(cfg["rounds"]):
            order = list(backends) if r % 2 == 0 else list(reversed(backends))
            for name in order:
                samples, mode = _time(torch, backends[name], x, out, cfg)
                modes[name] = mode
                rounds[name].append({"round": r + 1, "samples_ms": samples,
                                     "median_ms": summarize(samples)["median"]})
        summary = {}
        for name, values in rounds.items():
            ms = [v["median_ms"] for v in values]
            summary[name] = {"rounds": values, "timing_mode": modes[name],
                             "statistics": summarize(ms),
                             "effective_bandwidth_gbs": effective_bandwidth_gbs(m, n, summarize(ms)["median"])}
        all_results.append({"shape": shape, "correctness": correctness, "backends": summary,
                            "cute_speedup_vs_cuda": summary["cuda_cpp"]["statistics"]["median"] /
                            summary["cute_dsl"]["statistics"]["median"]})
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = Path(config.get("output_dir", "results")) / config["hardware"]["profile"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {"experiment": config["experiment"], "hardware": device, "benchmark": cfg,
               "backend_load_ms": {k: b.load_ms for k, b in backends.items()}, "shapes": all_results}
    (outdir / "results.json").write_text(json.dumps(payload, indent=2))
    with (outdir / "samples.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["m","n","backend","round","sample","latency_us"])
        for item in all_results:
            for name, data in item["backends"].items():
                for rd in data["rounds"]:
                    for i, ms in enumerate(rd["samples_ms"], 1):
                        w.writerow([item["shape"]["m"], item["shape"]["n"], name, rd["round"], i, ms*1000])
    diag = os.getenv("RUNRELAY_DIAGNOSTICS_DIR")
    if diag:
        primary = cfg["primary_shape"]
        chosen = next(x for x in all_results if x["shape"] == primary)
        vals = {}
        for name in ("cute_dsl", "cuda_cpp"):
            vals[name + "_latency_us"] = chosen["backends"][name]["statistics"]["median"] * 1000
            vals[name + "_effective_bandwidth_gbs"] = chosen["backends"][name]["effective_bandwidth_gbs"]
        vals["cute_speedup_vs_cuda"] = chosen["cute_speedup_vs_cuda"]
        p = Path(diag) / "metrics.json"; p.write_text(json.dumps({"values": vals, "conditions": {"profile": config["hardware"]["profile"], "shape": primary, "dtype": "bf16"}}))
    print(outdir)
