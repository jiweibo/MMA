"""Small, operator-local benchmark entry point.

Each implementation module exports run(x, out) -> Tensor.
"""
import argparse, csv, datetime as dt, importlib, json, os, platform
from pathlib import Path
import torch
from common import correctness, measure, summarize, effective_bandwidth_gbs

ROOT = Path(__file__).resolve().parents[2]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/h20.json")
    p.add_argument("--only", nargs="*", help="implementation names")
    p.add_argument("--shape", help="run one MxN shape, e.g. 4096x1024")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():\n        cfg_path = cfg_path.resolve() if cfg_path.exists() else (Path(__file__).parent / cfg_path).resolve()
    cfg = json.loads(cfg_path.read_text())
    names = args.only or cfg["implementations"]
    if args.list:
        print("\n".join(cfg["implementations"])); return
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    cc = list(torch.cuda.get_device_capability())
    hw = cfg["hardware"]
    if cc != hw["compute_capability"]:
        msg = f"expected SM{hw['compute_capability'][0]}{hw['compute_capability'][1]}, got {cc}"
        if hw.get("strict", False): raise RuntimeError(msg)
        print("WARNING:", msg)
    modules = {name: importlib.import_module(f"implementations.{name}") for name in names}
    rows, results = [], []
    for m, n in cfg["shapes"]:
        torch.manual_seed(cfg.get("seed", 20261213) + m * 31 + n)
        x = torch.randn((m,n), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(x)
        checks = {}
        for name, mod in modules.items():
            checks[name] = correctness(torch, mod.run, x, out, cfg["atol"], cfg["rtol"])
        samples_by_name = {name: [] for name in names}
        timing_modes = {}
        for r in range(cfg["rounds"]):
            order = names if r % 2 == 0 else list(reversed(names))
            for name in order:
                samples, mode = measure(torch, modules[name].run, x, out, cfg)
                samples_by_name[name].append(samples)
                timing_modes[name] = mode
        backends = {}
        for name in names:
            round_medians = [summarize(s)["median_ms"] for s in samples_by_name[name]]
            stats = summarize(round_medians)
            bw = effective_bandwidth_gbs(m, n, stats["median_ms"])
            backends[name] = {"timing": timing_modes[name], "rounds_ms": samples_by_name[name],
                              "summary": stats, "effective_bandwidth_gbs": bw}
            for ridx, sample_set in enumerate(samples_by_name[name], 1):
                for sidx, ms in enumerate(sample_set, 1):
                    rows.append([m,n,name,ridx,sidx,ms*1000])
        results.append({"shape":[m,n], "correctness":checks, "implementations":backends})
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = Path(cfg.get("output_dir","results")) / hw["name"] / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {"device":props.name, "compute_capability":cc, "torch":torch.__version__,
               "torch_cuda":torch.version.cuda, "python":platform.python_version(),
               "hardware_profile":hw["name"], "config":cfg, "results":results}
    (outdir/"results.json").write_text(json.dumps(payload, indent=2))
    with (outdir/"samples.csv").open("w", newline="") as f:
        w=csv.writer(f); w.writerow(["m","n","implementation","round","sample","latency_us"]); w.writerows(rows)
    diag=os.getenv("RUNRELAY_DIAGNOSTICS_DIR")
    if diag:
        primary=cfg["primary_shape"]
        chosen=next(x for x in results if x["shape"]==primary)
        vals={}
        for name,data in chosen["implementations"].items():
            vals[f"{name}_latency_us"]=data["summary"]["median_ms"]*1000
            vals[f"{name}_effective_bandwidth_gbs"]=data["effective_bandwidth_gbs"]
        Path(diag,"metrics.json").write_text(json.dumps({"values":vals,"conditions":{"shape":primary,"dtype":"bf16","profile":hw["name"]}}))
    print(outdir)

if __name__=="__main__": main()
