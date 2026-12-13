"""Small shared helpers for correctness and GPU timing."""

import math
import statistics


def percentile(values, p):
    values = sorted(float(value) for value in values)
    position = (len(values) - 1) * p / 100.0
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(values):
    median = statistics.median(values)
    return {
        "median_us": median,
        "mad_us": statistics.median(abs(float(value) - median) for value in values),
        "p50_us": percentile(values, 50),
        "p95_us": percentile(values, 95),
        "min_us": min(values),
        "max_us": max(values),
        "samples": len(values),
    }


def effective_bandwidth_gbs(rows, columns, latency_us, bytes_per_element=2):
    # Logical traffic: one input read and one output write.
    return rows * columns * bytes_per_element * 2 / (latency_us * 1000.0)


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
    """Prepare exactly one timing mode; graph failures never silently become eager samples."""
    launches = int(config["launches"])

    def launch_many():
        for _ in range(launches):
            run()

    mode = config.get("timing", "graph")
    if mode == "eager":
        return launch_many, "eager"
    if mode != "graph":
        raise ValueError(f"Unknown timing mode {mode!r}; expected 'graph' or 'eager'.")

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            launch_many()
    except Exception as exc:
        raise RuntimeError(
            "CUDA Graph capture failed while timing='graph'. "
            "Fix the implementation or rerun explicitly with timing='eager'. "
            f"Original error: {exc}"
        ) from exc
    return graph.replay, "cuda_graph"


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
                sample_values.append(
                    start.elapsed_time(stop) * 1000.0 / int(config["launches"])
                )
            samples_by_name[name].append(sample_values)
    return samples_by_name, timing_modes
