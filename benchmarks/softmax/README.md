# BF16 Softmax Benchmark

这个目录只做一件事：比较同一个 BF16 Softmax 在不同 Kernel 实现上的正确性和性能。

## 目录

```text
benchmarks/softmax/
  benchmark.py   # 公共逻辑：输入、正确性、计时、统计、结果
  config.json    # shape、warmup、rounds 等实验参数
  cuda.py        # CUDA C++ kernel + nvcc 编译/调用
  cute.py        # CuTe DSL kernel
  triton.py      # Triton kernel
  tilelang.py    # TileLang kernel
  profile.sh     # 单个实现的 NCU 分析
```

每个实现文件只需提供：

```python
def prepare(x, y, stream_ptr):
    # compile / JIT，并返回一个无参数的 launch 函数
    def run():
        ...
    return run
```

不做通用 Adapter、插件注册或多层配置抽象。添加一种实现时，只新增一个 Python 文件，并在 config.json 的 implementations 中加入名称。

## 运行

从 MMA 仓库根目录执行：

```bash
# 默认 CUDA C++ + CuTe DSL
python benchmarks/softmax/benchmark.py

# 只验证正确性，不计时
python benchmarks/softmax/benchmark.py --check-only

# 只运行指定实现
python benchmarks/softmax/benchmark.py --only cuda cute

# 指定 shape
python benchmarks/softmax/benchmark.py --shapes 1x256 4096x1024

# 添加 Triton / TileLang 对比
python benchmarks/softmax/benchmark.py --only cuda cute triton tilelang
```

Triton 和 TileLang 文件提供简洁的基础实现，首次调用由对应框架 JIT 编译；本 PR 未在目标 GPU 上验证它们的工具链兼容性。优化版本直接在对应文件内修改。CUDA C++ 源码嵌入 cuda.py，CuTe DSL kernel 放在 cute.py。

## 对比口径

- 输入 / 输出：BF16；中间计算：FP32。
- Reference：`torch.softmax(x.float(), dim=-1).to(torch.bfloat16)`。
- 小 M 额外检查常量输入和大动态范围输入。
- 每轮交替实现执行顺序，减少顺序偏差。
- 默认 CUDA Graph 计时；可在 config.json 将 timing 改为 eager。
- 每个 sample 由 CUDA Event 计时，按 launches 归一化为单次 Kernel latency。
- 报告 median、MAD、P50、P95、有效带宽和相对 baseline 的 speedup。
- 有效带宽按一次 BF16 读和一次 BF16 写估算：logical bytes = M * N * 4。它不是 NCU 测得的 DRAM 实际流量。

结果写入 results/<GPU profile>/<timestamp>/results.json 和 samples.csv。

## Nsight Compute

NCU 单独运行，不混入常规计时：

```bash
bash benchmarks/softmax/profile.sh cute 4096x1024
bash benchmarks/softmax/profile.sh cuda 4096x1024
```

脚本先预热并编译，再通过 CUDA profiler start/stop 只暴露一个 Kernel launch 给 NCU。NCU 时间不作为 Benchmark latency。

## GPU / RunRelay

公共远程配置放在 `benchmarks/common/runrelay/`：

- `h20.json`：H20 / SM90。
- `6000d.json`：RTX 6000D / Blackwell SM120。
- `run.sh`：预检、Benchmark、NCU 的统一入口。

从 MMA 根目录生成本地 RunRelay 配置：

```bash
bash benchmarks/common/runrelay/prepare.sh h20
# 编辑生成的 .runrelay.h20.json，填入 SSH alias 和实际 GPU UUID
runrelay --config .runrelay.h20.json doctor
runrelay --config .runrelay.h20.json run preflight
RUNRELAY_OWNER=softmax-bench runrelay --config .runrelay.h20.json start bench
```

6000D 使用 `bash benchmarks/common/runrelay/prepare.sh 6000d`，生成 `.runrelay.6000d.json`。模板保留在 `benchmarks/common/runrelay/`；生成到仓库根目录是为了让 RunRelay 的上传根目录与 MMA 仓库根目录一致。RunRelay 只负责远程执行、GPU UUID 资源锁和结果回收；Kernel 计时逻辑完全在 benchmark.py 内。

SM120 需要目标机器上的 CUDA Toolkit、PyTorch、CuTe DSL、Triton、TileLang 和 Nsight Compute 版本实际支持。配置中的 SM120 只指定编译目标，不代表已完成实机兼容性验证。

## 当前实验边界

CUDA C++ 和 CuTe DSL 复用了此前的 BF16 Softmax 实现：每 Warp 一行、每 CTA 四行、每 lane 128-bit BF16 packet、FP32 max/sum、XOR Warp Reduction。支持 N=256/512/1024/2048 和 M 非 4 整除。

本 PR 不包含任何虚构性能数据；H20 和 6000D 的实测必须在对应 GPU 上执行。
