# MMA
Matrix Multiplication Addition

```bash
apt install libunwind-dev

cmake .. \
  -DCUDA_DIR=/usr/local/cuda \
  -DCUTLASS_DIR=... \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON 
```

[Qwen3.5-0.8B Decode 线性层评测](kernels/sgemv/README.md) · BF16 / FP8 / NVFP4，含离线分析和 H20、6000D 实测命令。
