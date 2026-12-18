# MMA Kernel Agent V0.1

A deliberately small, opt-in evaluator for handwritten and Agent-generated GPU kernels.
It reuses the existing `prepare(x, y, stream_ptr)` contract and
`common.benchmark` timing/correctness helpers. It does not generate code or launch
remote jobs.

## Safety model

- Candidate Python is executable code. The default invocation refuses to run.
- Review each candidate source and its dependencies, then explicitly pass
  `--allow-execution`.
- Each candidate runs in a fresh subprocess. A compile/JIT/runtime/verification
  failure is recorded for that candidate; the orchestrator continues with the next.
- This is fault isolation, not a security sandbox. Do not run untrusted code on a
  machine with credentials, sensitive files, or production GPU workloads.

## Candidate interface

Each candidate exports `prepare(x, y, stream_ptr) -> callable`, matching MMA's
existing Softmax interface. The V0.1 example is a reviewed PyTorch native BF16
baseline. Add Agent candidates as source files under this directory and register
them in `candidates.json`.

Record provenance in each manifest entry: `kind`, `agent`, `model`,
`prompt` (or prompt hash), `generated_at`, `source_revision`, and
`reviewed`. The evaluator stores the manifest and source SHA256 in its report.

## Offline checks

The offline tests exercise manifest validation, source hashing, and ranking
eligibility without importing candidate code or requiring CUDA:

```bash
python -m unittest kernels.softmax.agents.test_agent_benchmark -v
```

## H20 / RTX 6000D runs

Run on the target host after reviewing the candidate source:

```bash
# H20: first confirm the device index and record its identity
nvidia-smi -L
python kernels/softmax/agents/benchmark.py \
  --manifest kernels/softmax/agents/candidates.json \
  --device 0 --shapes 4096x1024 32768x2048 \
  --timing graph --allow-execution

# RTX 6000D: run the same workload on the 6000D host
nvidia-smi -L
python kernels/softmax/agents/benchmark.py \
  --manifest kernels/softmax/agents/candidates.json \
  --device 0 --shapes 4096x1024 32768x2048 \
  --timing graph --allow-execution
```

Use `--timing eager` only as an explicit alternate measurement mode. Reports are
written beneath `kernels/softmax/agents/results/<UTC timestamp>/`. Rankings are
per shape and include only candidates that pass all correctness cases. Compare
H20 and 6000D reports separately; do not combine device rankings.

## V0.1 scope and limitations

- Softmax, BF16, contiguous 2D tensors, N in {256, 512, 1024, 2048}.
- Correctness uses MMA's existing `verify_case` and therefore its tolerances.
- Each candidate is isolated from other candidates by process, not OS sandbox.
- No Agent generation, remote execution, automatic approval, or PR merge.
- CUDA hardware results must be collected on the named target GPUs; offline tests
  do not claim GPU correctness or performance.
