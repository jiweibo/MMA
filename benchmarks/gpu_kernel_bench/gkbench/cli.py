import argparse
import json
from pathlib import Path
from .config import load_config, check_paths
from .runner import run

def main():
    p = argparse.ArgumentParser(prog="mma-gkbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("validate", "plan", "bench"):
        q = sub.add_parser(cmd); q.add_argument("--config", required=True)
        if cmd == "validate": q.add_argument("--check-paths", action="store_true")
    args = p.parse_args()
    cfg, path = load_config(args.config)
    repo_root = Path(__file__).resolve().parents[3]
    if args.cmd == "validate":
        missing = check_paths(cfg, repo_root) if args.check_paths else []
        if missing: raise SystemExit("\n".join(missing))
        print(json.dumps({"valid": True, "profile": cfg["hardware"]["profile"]}, indent=2))
    elif args.cmd == "plan":
        print(json.dumps({"profile": cfg["hardware"]["profile"], "shapes": cfg["benchmark"]["shapes"],
                          "rounds": cfg["benchmark"]["rounds"], "timing": "CUDA Event / optional CUDA Graph",
                          "profiling": "Nsight Compute is a separate task"}, indent=2))
    else:
        run(cfg, path, repo_root)

if __name__ == "__main__":
    main()
