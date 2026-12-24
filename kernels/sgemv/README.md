# Qwen3.5-0.8B Decode 线性层评测

从仓库根目录执行。原有 `sgemv.py` 导入时会编译并运行 FP32 扩展，保留它的行为。
新入口只在实测时导入 PyTorch。它复用 `common.benchmark.prepare_workload` 和
`summarize`，按一次 Decode 中的实际调用次数汇总不同矩阵。

## 先离线检查

```bash
python -m unittest discover -s tests -p 'test_qwen35_decode.py' -v
python -m kernels.sgemv.decode --profile h20 --plan --output h20-plan.json
python -m kernels.sgemv.decode --profile 6000d --layout split --plan --output split-plan.json
```

Python 3.12 即可执行计划。离线测试里有一项 NumPy 重排检查，缺少 NumPy 时该项跳过。
`--plan` 只输出矩阵、流量、硬件限制和理论估算。指定 `--peak-gbs` 才会按给定的十进制 GB/s
计算时间和吞吐。不要将其他 SKU 的带宽代入，也不要把 `unsupported` 的理论行当作可执行配置。

## 核对工作量

依据 [Qwen 官方配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json)
及 [Transformers 投影定义](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)。
单卡、无 TP、每条序列一步生成一个 token。用同一份合成 BF16 输入和权重对比各后端，按投影固定随机种子。
不下载权重。测量 `X[B,K] @ W[N,K].T → Y[B,N]`，B=1 对应 GEMV 工作量，B>1 使用矩阵乘。

| 投影 | split 权重 N×K | 默认 fused 权重 N×K | fused 每步次数 |
|---|---|---|---:|
| MLP gate、up | 2 × 3584×1024 | 7168×1024 | 24 |
| MLP down | 1024×3584 | 同左 | 24 |
| 全注意力 Q 含门、K、V | 4096×1024，2 × 512×1024 | 5120×1024 | 6 |
| 全注意力 O | 1024×2048 | 同左 | 6 |
| GDN QKV、Z | 6144×1024，2048×1024 | 8192×1024 | 18 |
| GDN b、a | 2 × 16×1024 | 32×1024 | 18 |
| GDN out | 1024×2048 | 同左 | 18 |
| LM head | 248320×1024 | 同左 | 1 |

Q 宽度来自 8×256×2，最后一项是输出门。GDN 的 K、V 各为 16×128。
fused 表示沿 N 拼接共享输入的权重，只评测线性运算。两种布局分别为 115 和 187 次调用，
各覆盖 751,894,528 个权重元素。共享 embedding 只计一次全词表投影。
默认所有线性层采用指定精度。实际引擎若保留输出层或小投影，请分别加 `--keep-head`、`--keep-ba`，
这些行的 `operator` 为 BF16 mm。对照实验请保持两边的保留策略一致。

## 在目标卡本地执行

用独占 GPU、支持该 SM 的 CUDA PyTorch（含返回 Tensor 的 `torch._scaled_mm`）及相匹配的驱动。
FlashInfer 路径需额外准备兼容的 flashinfer-python 0.7.x、相应内核或本地 JIT 工具链，
cuDNN 路径还依赖兼容的 cuDNN。先检查 `nvidia-smi` 中的卡名和驱动。
程序按仓库的 `scripts/runrelay/run.sh` 检查 SM90 / SM120，同一 SM 的其他 SKU 也能通过。
所有命令都在本机运行，无需提交任务。以下使用可见的第 0 张卡。

```bash
# H20。原生 NVFP4 会明确 SKIP。没有 FlashInfer 时可以删掉 fi_fp8。
CUDA_VISIBLE_DEVICES=0 python -m kernels.sgemv.decode --profile h20 \
  --backends mm mv scaled scaled_fast fi_fp8 cutlass --batches 1 2 4 8 16 32 \
  --cache hot cold --scope core --output h20-core.json

# 6000D。先用小规模检查后端、精度和 Graph 捕获。
CUDA_VISIBLE_DEVICES=0 python -m kernels.sgemv.decode --profile 6000d \
  --only gdn_ba mlp_down --batches 1 8 --samples 5 \
  --backends mm scaled cutlass cudnn --output 6000d-smoke.json

# 6000D。分别测量预量化输入和每步动态量化。
for scope in core dynamic; do
  CUDA_VISIBLE_DEVICES=0 python -m kernels.sgemv.decode --profile 6000d \
    --backends mm mv scaled scaled_fast fi_fp8 cutlass cudnn --batches 1 2 4 8 16 32 \
    --cache hot cold --scope "$scope" --output "6000d-$scope.json" || break
done
```

| 后端 | 运算 | 比较重点 |
|---|---|---|
| mm / mv | PyTorch BF16 mm / mv | 通用基线，mv 仅 B=1 |
| scaled / scaled_fast | PyTorch FP8 E4M3，逐张量 FP32 scale | 同一组输入，对比快速累加及误差 |
| fi_fp8 | [FlashInfer bmm_fp8](https://docs.flashinfer.ai/generated/flashinfer.gemm.bmm_fp8.html) cuBLAS | BMM 个数为 1，M=B，便于与 scaled 对照 |
| cutlass / cudnn | [FlashInfer mm_fp4](https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_fp4.html) 指定后端 | 真正的 NVFP4 W4A4，SM120 上逐形状检查可用性 |

`core` 在计时前准备所有操作数。`dynamic` 仅预处理权重，计入激活 amax、量化、scale 处理及矩阵乘。
FP8 使用 PyTorch 分步量化，NVFP4 使用 [nvfp4_quantize](https://docs.flashinfer.ai/generated/flashinfer.quantization.nvfp4_quantize.html)。
比较 dynamic 和 core 可判断当前实现的量化开销，不能外推为引擎中的融合量化成本。
两种模式都输出 BF16。预热、参考计算、编译、捕获和正确性检查均在计时外。

```mermaid
flowchart TD
  A["同一份 X、W"] --> B["FP32 原始参考"]
  A --> C["准备目标精度操作数"]
  C --> D["独立解包后做 FP32 乘法"]
  C --> E["预热并捕获单次调用"]
  E --> F{"缓存条件"}
  F -->|hot| G["相同地址预跑一次"]
  F -->|cold| H["访问驱逐缓冲区"]
  G --> I["CUDA Event 计时一次调用"]
  H --> I
  I --> J["检查输出并统计延迟"]
  D --> J
  B --> J
```

- `kernel_rel_l2` 对比解量化操作数的 FP32 乘积，`total_rel_l2` 对比原始 BF16 转 FP32 的乘积。
  两者使用全矩阵相对 L2，冒烟阈值分别为 0.01 和 0.5，超限、非有限值或输出规格错误会失败。
  这只能排查算子异常。需要用真实样本单独验证模型精度。
- hot 表示连续复用相同地址，大词表仍可能超出 L2。cold 在同一 stream 的起始事件前读写
  256 MiB 独立缓冲区，可通过 `--evict-mib` 加大。每个样本只计一次调用。
  这是驱逐近似，实际命中率需用 profiler 确认。极短调用可能受事件分辨率、主机提交间隙和频率波动影响。
- 默认每项预热 10 次、采样 50 次。JSON 记录原始微秒样本、P50/P95、MAD、逻辑 GB/s 和有效 TFLOP/s。
  `effective_gbs = logical_bytes / (median_us × 1000)`。读 X、W 和必要 scale 各一次，写 Y 一次。
  NVFP4 每字节两个 E2M1，每 16 个元素一个 E4M3 scale，按 128×4 填充，另计 FP32 alpha。
  dynamic 以 BF16 X 和预打包权重为边界，不含内部临时流量。热缓存下逻辑 GB/s 可能超过显存峰值。
- `SKIP` 给出硬件、批量或依赖原因。后端执行、数值或捕获失败记 `FAIL`，不以其他精度替代。
  可另跑 `--timing eager` 定位 Graph 问题，分开比较结果。实测退出码 1 表示失败或未完成，
  2 表示缺依赖或没有通过项。预期硬件限制与 mv 的批量限制允许跳过。检查 JSON 中的逐项状态。

## 从算子到整步 Decode

以 `--context L` 个历史 token、BF16 KV、默认 FP32 GDN 状态为例。
假定权重每步从显存流入一次，各序列独立，状态每步读写一次。采用十进制带宽 P（GB/s）。

| 项目 | 每步字节数 |
|---|---|
| W | 各投影的权重和 scale 存储量乘以调用次数再求和 |
| KV 读取和追加 | B × 6 × 2 × 512 × 2 × (L+1) |
| GDN 递归状态 | B × 18 × 2 × 16 × 128 × 128 × state_bytes |
| 卷积历史 | B × 18 × 2 × 3 × 6144 × 2 |

将四项相加得到 D。权重时间下界为 W/(1000P) 微秒，整步带宽模型下界为 D/(1000P) 微秒，
聚合吞吐上界为 B×10⁹P/D token/s。这些是给定流量假设下的理想值。
引擎若使用两字节递归状态，加 `--state-bytes 2`。未计视觉编码、prefill、MTP、算力限制、
除状态外的中间读写、归一化、采样及调度。缓存驻留、状态布局、融合、并行和投机解码都会改变假设。

**理论对照，非 GPU 测量**。默认 fused、L=8192，表中倍数是同一带宽下 BF16 的 D 除以对应 D。

| 配置 | B=1 总流量 MB | B=1 吞吐比 | B=8 吞吐比 | B=32 吞吐比 |
|---|---:|---:|---:|---:|
| BF16 | 1643.54 | 1.00× | 1.00× | 1.00× |
| FP8 | 891.65 | 1.84× | 1.40× | 1.14× |
| NVFP4 | 562.80 | 2.92× | 1.70× | 1.22× |
| FP8，输出层 BF16 | 1145.93 | 1.43× | 1.23× | 1.09× |
| NVFP4，输出层 BF16 | 928.33 | 1.77× | 1.38× | 1.14× |

B=1 时输出层占线性权重元素的 33.82%，建议先验证其量化策略。B=32 时仅状态流量已约 4.47 GB/步，
低精度权重节省的时间占比随之下降。大 batch 还应检查计算瓶颈。

已有同卡、同配置、固定 B 和上下文的整步实测后，将核实的显存 GB/s 和整步微秒值分别填入
`PEAK_GBS`、`STEP_US`。以下以全 FP8 为例，按真实部署调整参数。

```bash
python -m kernels.sgemv.decode --profile 6000d --batches 1 --backends scaled \
  --cache cold --scope dynamic --context 8192 \
  --peak-gbs "${PEAK_GBS:?set verified GB/s}" --decode-us "${STEP_US:?set step latency in us}" \
  --output decode-gap.json
```

看 `comparison` 中的 `by_projection_us`，按“中位数 × 调用次数”定位热点。
`linear_over_weights_floor` 比较线性层和权重下界，`observed_over_decode_floor` 比较实测整步和整步下界，
`ceiling_fraction` 给出实际吞吐相对理想吞吐的比例。缺任一投影时只列出 `missing`。
`observed_minus_linear_us` 是同口径检查的线索，不能直接解释为非线性层耗时。
若为负，先检查引擎融合、缓存、真实量化后端与计时范围。用真实引擎的时间线进一步归因。
