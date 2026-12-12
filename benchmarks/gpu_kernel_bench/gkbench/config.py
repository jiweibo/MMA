import json
from pathlib import Path

BACKENDS = {"cuda_cpp", "cute_dsl"}

def load_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    bindings = data.get("bindings_file")
    if bindings:
        bp = path.parent / bindings
        data["backends"] = json.loads(bp.read_text(encoding="utf-8"))
    errors = validate(data)
    if errors:
        raise ValueError("Invalid benchmark config:\n- " + "\n- ".join(errors))
    return data, path

def validate(data):
    errors = []
    if data.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    hw = data.get("hardware", {})
    if not hw.get("profile") or not isinstance(hw.get("expected_compute_capability"), list):
        errors.append("hardware profile and expected_compute_capability are required")
    bench = data.get("benchmark", {})
    for k in ("warmup", "samples", "rounds", "graph_repeats"):
        if not isinstance(bench.get(k), int) or bench[k] < 1:
            errors.append(f"benchmark.{k} must be a positive integer")
    if bench.get("input_dtype") != "bfloat16" or bench.get("output_dtype") != "bfloat16":
        errors.append("BF16 Softmax profile requires BF16 input and output")
    if bench.get("accum_dtype") != "float32":
        errors.append("accum_dtype must be float32")
    shapes = bench.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        errors.append("benchmark.shapes must be a non-empty list")
    else:
        for i, shape in enumerate(shapes):
            if not isinstance(shape, dict) or not all(isinstance(shape.get(k), int) and shape[k] > 0 for k in ("m", "n")):
                errors.append(f"shape[{i}] must have positive integer m and n")
    backends = data.get("backends", {})
    if set(backends) != BACKENDS:
        errors.append("backends must define exactly cuda_cpp and cute_dsl")
    for name, cfg in backends.items():
        expected = "torch_extension" if name == "cuda_cpp" else "python_module"
        if cfg.get("kind") != expected or not cfg.get("function"):
            errors.append(f"invalid backend declaration: {name}")
        if cfg.get("call_style", "inplace") not in ("inplace", "return"):
            errors.append(f"{name}.call_style must be inplace or return")
        if name == "cuda_cpp" and not cfg.get("sources"):
            errors.append("cuda_cpp.sources must be non-empty")
        if name == "cute_dsl" and not cfg.get("module_path"):
            errors.append("cute_dsl.module_path is required")
    return errors

def check_paths(data, repo_root):
    missing = []
    for name, cfg in data["backends"].items():
        paths = cfg.get("sources", []) if name == "cuda_cpp" else [cfg.get("module_path")]
        for rel in paths:
            p = (repo_root / rel).resolve()
            if not p.is_file():
                missing.append(f"{name}: {p}")
    return missing
