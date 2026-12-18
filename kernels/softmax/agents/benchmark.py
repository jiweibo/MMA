#!/usr/bin/env python3
"""MMA Kernel Agent V0.1: isolated candidate evaluator.

Candidate modules must expose prepare(x, y, stream_ptr) -> callable.
No candidate code is imported unless --allow-execution is supplied.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path):
    manifest_path = Path(path).resolve()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data.get("candidates"), list) or not data["candidates"]:
        raise ValueError("manifest.candidates must be a non-empty list")
    names = [item["name"] for item in data["candidates"]]
    if len(names) != len(set(names)):
        raise ValueError("candidate names must be unique")
    for item in data["candidates"]:
        source = (ROOT / item["path"]).resolve()
        if ROOT not in source.parents or not source.is_file():
            raise ValueError(f"candidate source must be an existing file under MMA: {item['path']}")
        if not item.get("name") or not item.get("path"):
            raise ValueError("each candidate requires name and path")
    return data, manifest_path


def worker(candidate, shapes, options, output_path):
    import torch
    from common.benchmark import time_implementations, verify_case

    result = {
        "name": candidate["name"],
        "source": candidate["path"],
        "provenance": candidate.get("provenance", {}),
        "source_sha256": sha256(ROOT / candidate["path"]),
        "status": "failed",
        "shapes": [],
    }
    if not torch.cuda.is_available():
        result["error"] = "CUDA is not available"
        Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return

    source = (ROOT / candidate["path"]).resolve()
    spec = importlib.util.spec_from_file_location("mma_agent_candidate", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load candidate: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prepare = getattr(module, candidate.get("entrypoint", "prepare"), None)
    if not callable(prepare):
        raise TypeError("candidate must export callable prepare(x, y, stream_ptr)")

    device_index = int(options.get("device", 0))
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    torch.manual_seed(int(options.get("seed", 2026)))
    stream = torch.cuda.Stream(device=device)
    passed_shapes = 0

    with torch.cuda.stream(stream), torch.inference_mode():
        for shape in shapes:
            rows, columns = map(int, shape)
            item = {"shape": [rows, columns], "build": "pending", "correctness": "pending"}
            try:
                x = torch.randn((rows, columns), device=device, dtype=torch.bfloat16)
                y = torch.empty_like(x)
                run = prepare(x, y, stream.cuda_stream)
                if not callable(run):
                    raise TypeError("prepare() must return a callable runner")
                run()
                stream.synchronize()
                item["build"] = "pass"

                cases = {}
                for label in ("random", "constant", "wide"):
                    if label == "constant":
                        x.fill_(17.0)
                    elif label == "wide":
                        x.normal_(mean=-30.0, std=16.0)
                        x[:, 0].fill_(60.0)
                        if columns > 1:
                            x[::2, -1].fill_(61.0)
                    else:
                        x.normal_()
                    try:
                        reports = verify_case(
                            torch, label, x, {candidate["name"]: y},
                            {candidate["name"]: run}, stream,
                            float(options.get("atol", 0.002)),
                            float(options.get("rtol", 0.02)),
                            float(options.get("mass_atol", 0.005)),
                        )
                        cases[label] = {"status": "pass", "metrics": reports[candidate["name"]]}
                    except Exception as exc:
                        cases[label] = {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}
                        break
                item["cases"] = cases
                if any(case["status"] != "pass" for case in cases.values()):
                    item["correctness"] = "fail"
                    item["error"] = next(case.get("error") for case in cases.values() if case["status"] == "fail")
                    result["shapes"].append(item)
                    continue

                item["correctness"] = "pass"
                samples, modes = time_implementations(
                    torch, {candidate["name"]: run},
                    {
                        "warmup": int(options.get("warmup", 20)),
                        "launches": int(options.get("launches", 50)),
                        "samples": int(options.get("samples", 15)),
                        "rounds": int(options.get("rounds", 5)),
                        "timing": options.get("timing", "graph"),
                    },
                    stream,
                )
                from common.benchmark import summarize
                flat = [v for round_values in samples[candidate["name"]] for v in round_values]
                item["timing"] = modes[candidate["name"]]
                item["performance"] = summarize(flat)
                item["performance"]["effective_bandwidth_gbs"] = (
                    rows * columns * 4 / (item["performance"]["median_us"] * 1000.0)
                )
                passed_shapes += 1
            except Exception as exc:
                item["error"] = f"{type(exc).__name__}: {exc}"
                item["build"] = "fail" if item["build"] == "pending" else item["build"]
                if item["correctness"] == "pending":
                    item["correctness"] = "not_run"
            result["shapes"].append(item)

    result["status"] = "passed" if passed_shapes == len(shapes) else ("partial" if passed_shapes else "failed")
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    result["source_hashes"] = {
        "candidate": result["source_sha256"],
        "evaluator": sha256(HERE),
        "common_benchmark": sha256(ROOT / "common" / "benchmark.py"),
    }
    result["toolchain"] = {
        "git_commit": git_commit,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
    }
    Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="kernels/softmax/agents/candidates.json")
    parser.add_argument("--shapes", nargs="+", default=["4096x1024", "32768x2048"])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--allow-execution", action="store_true",
                        help="explicitly authorize importing and executing reviewed candidate code")
    parser.add_argument("--timing", choices=("graph", "eager"), default="graph")
    parser.add_argument("--worker-candidate")
    parser.add_argument("--worker-output")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if args.worker_candidate:
        if not args.allow_execution:
            raise SystemExit("安全保护：worker 同样需要显式 --allow-execution。")
        candidate = json.loads(args.worker_candidate)
        worker(candidate, [tuple(map(int, s.lower().split("x"))) for s in args.shapes],
               vars(args), args.worker_output)
        return

    manifest, manifest_path = load_manifest(args.manifest)
    if not args.allow_execution:
        raise SystemExit(
            "安全保护：默认不导入或执行候选代码。审查源码后，显式添加 --allow-execution。"
        )
    shapes = [tuple(map(int, value.lower().split("x"))) for value in args.shapes]
    if any(rows < 1 or columns not in (256, 512, 1024, 2048) for rows, columns in shapes):
        raise SystemExit("V0.1 supports positive M and N in {256,512,1024,2048}.")
    output_root = ROOT / manifest.get("output_dir", "kernels/softmax/agents/results")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = output_root / stamp
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []

    for index, candidate in enumerate(manifest["candidates"]):
        report_path = output_dir / f"candidate-{index:03d}.json"
        command = [
            sys.executable, str(HERE), "--worker-candidate", json.dumps(candidate),
            "--worker-output", str(report_path),
            "--shapes", *[f"{m}x{n}" for m, n in shapes],
            "--device", str(args.device), "--timing", args.timing,
            "--allow-execution",
        ]
        try:
            completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                                       timeout=args.timeout, check=False)
            if completed.returncode != 0 or not report_path.exists():
                report = {
                    "name": candidate["name"], "source": candidate["path"],
                    "status": "failed",
                    "error": f"worker exit={completed.returncode}; stderr={completed.stderr[-4000:]}",
                }
            else:
                report = json.loads(report_path.read_text(encoding="utf-8"))
        except subprocess.TimeoutExpired:
            report = {"name": candidate["name"], "source": candidate["path"],
                      "status": "timeout", "error": f"exceeded {args.timeout}s"}
        reports.append(report)
        print(f"{candidate['name']}: {report['status']}", flush=True)

    rankings = {}
    for shape in shapes:
        key = f"{shape[0]}x{shape[1]}"
        eligible = []
        for report in reports:
            for item in report.get("shapes", []):
                if item.get("shape") == list(shape) and item.get("correctness") == "pass" and "performance" in item:
                    eligible.append({
                        "name": report["name"],
                        "median_us": item["performance"]["median_us"],
                        "p95_us": item["performance"]["p95_us"],
                        "source_sha256": report.get("source_sha256"),
                        "provenance": report.get("provenance", {}),
                    })
        rankings[key] = sorted(eligible, key=lambda row: row["median_us"])

    payload = {
        "schema_version": "0.1",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "manifest": str(manifest_path.relative_to(ROOT)),
        "manifest_sha256": sha256(manifest_path),
        "device_index": args.device,
        "timing_requested": args.timing,
        "candidate_reports": reports,
        "rankings_by_shape": rankings,
        "policy": "Only correctness-passing candidates are ranked; no synthetic performance values.",
    }
    (output_dir / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Report: {output_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
