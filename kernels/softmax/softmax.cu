#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdexcept>
#include <torch/extension.h>
#include <torch/types.h>
#include <vector>

#define WARP_SIZE 32
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])

// FP32
// DS required for Online Softmax
struct __align__(8) MD {
  float m;
  float d;
};
// Warp Reduce for Online Softmax
template <const int kWarpSize = WARP_SIZE>
__device__ __forceinline__ MD warp_reduce_md_op(MD value) {
  unsigned int mask = 0xffffffff;
#pragma unroll
  for (int stride = kWarpSize >> 1; stride >= 1; stride >>= 1) {
    MD other;
    other.m = __shfl_xor_sync(mask, value.m, stride);
    other.d = __shfl_xor_sync(mask, value.d, stride);

    bool value_bigger = (value.m > other.m);
    MD bigger_m = value_bigger ? value : other;
    MD smaller_m = value_bigger ? other : value;

    value.d = bigger_m.d + smaller_m.d * __expf(smaller_m.m - bigger_m.m);
    value.m = bigger_m.m;
  }
  return value;
}

template <const int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
  for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, mask);
  }
  return val;
}

template <const int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float warp_reduce_max_f32(float val) {
#pragma unroll
  for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
  }
  return val;
}

// gird 1D block 1D, grid(N/256), block(256)
template <const int NUM_THREAD = 256>
__device__ float block_reduce_sum_f32(float val) {
  // always <= 32 warps per block (limited by 1024 threads per block)
  constexpr int NUM_WARPS = (NUM_THREAD + WARP_SIZE - 1) / WARP_SIZE;
  int warp = threadIdx.x / WARP_SIZE;
  int lane = threadIdx.x % WARP_SIZE;
  static __shared__ float shared[NUM_WARPS];

  float value = warp_reduce_sum_f32<WARP_SIZE>(val);
  if (lane == 0)
    shared[warp] = value;
  __syncthreads();
  value = (lane < NUM_WARPS) ? shared[lane] : 0.0f;
  value = warp_reduce_sum_f32<NUM_WARPS>(value);
  // need to broadcast value to all threads within warp
  value = __shfl_sync(0xffffffff, value, 0, 32);
  return value;
}

template <const int NUM_THREADS = 256>
__device__ float block_reduce_max_f32(float val) {
  // always <= 32 warps per block (limited by 1024 threads per block)
  constexpr int NUM_WARPS = (NUM_THREADS + WARP_SIZE - 1) / WARP_SIZE;
  int warp = threadIdx.x / WARP_SIZE;
  int lane = threadIdx.x % WARP_SIZE;
  static __shared__ float shared[NUM_WARPS];

  float value = warp_reduce_max_f32<WARP_SIZE>(val);
  if (lane == 0)
    shared[warp] = value;
  __syncthreads();
  value = (lane < NUM_WARPS) ? shared[lane] : -FLT_MAX;
  value = warp_reduce_max_f32<NUM_WARPS>(value);
  value = __shfl_sync(0xffffffff, value, 0, 32);
  return value;
}

// NOTE: softmax per-token
// Softmax x: (S,h), y: (S,h)
// grid(S*h/h), block(h), assume h<=1024
// one token per thread block, only support 64<=h<=1024 and 2^n
// HEAD_SIZE/KV_LEN=NUM_THREADS
template <const int NUM_THREADS = 256>
__global__ void softmax_f32_per_token_kernel(float *x, float *y, int N) {
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;

  float exp_val = (idx < N) ? expf(x[idx]) : 0.0f;
  float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val); // block sum
  // e^x_i/sum(e^x_0,...,e^x^n-1)
  if (idx < N)
    y[idx] = exp_val / exp_sum;
}

template <const int NUM_THREADS = 256 / 4>
__global__ void softmax_f32x4_per_token_kernel(float *x, float *y, int N) {
  const int tid = threadIdx.x;
  const int idx = (blockIdx.x * blockDim.x + tid) * 4;

  float4 reg_x = FLOAT4(x[idx]);
  float4 reg_exp;
  reg_exp.x = (idx + 0 < N) ? expf(reg_x.x) : 0.0f;
  reg_exp.y = (idx + 1 < N) ? expf(reg_x.y) : 0.0f;
  reg_exp.z = (idx + 2 < N) ? expf(reg_x.z) : 0.0f;
  reg_exp.w = (idx + 3 < N) ? expf(reg_x.w) : 0.0f;

  float exp_val = (reg_exp.x + reg_exp.y + reg_exp.z + reg_exp.w);
  float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val); // block sum
  // e^x_i/sum(e^x_0,...,e^x_n-1)
  if (idx + 3 < N) {
    float4 reg_y;
    reg_y.x = reg_exp.x / exp_sum;
    reg_y.y = reg_exp.y / exp_sum;
    reg_y.z = reg_exp.z / exp_sum;
    reg_y.w = reg_exp.w / exp_sum;
    FLOAT4(y[idx]) = reg_y;
  }
}

// safe_softmax per token
template <const int NUM_THREADS = 256>
__global__ void safe_softmax_f32_per_token_kernel(float *x, float *y, int N) {
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;

  float val = (idx < N) ? x[idx] : -FLT_MAX;
  float max_val = block_reduce_max_f32<NUM_THREADS>(val); // block max
  float exp_val = (idx < N) ? expf(val - max_val) : 0.0f;
  float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val); // block sum
  if (idx < N)
    y[idx] = exp_val / exp_sum;
}

template <const int NUM_THREADS = 256 / 4>
__global__ void safe_softmax_f32x4_per_token_kernel(float *x, float *y, int N) {
  const int tid = threadIdx.x;
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;

  float4 reg_x = FLOAT4(x[idx]);
  reg_x.x = (idx + 0 < N) ? reg_x.x : -FLT_MAX;
  reg_x.y = (idx + 1 < N) ? reg_x.y : -FLT_MAX;
  reg_x.z = (idx + 2 < N) ? reg_x.z : -FLT_MAX;
  reg_x.w = (idx + 3 < N) ? reg_x.w : -FLT_MAX;
  float val = reg_x.x;

  val = fmaxf(val, reg_x.y);
  val = fmaxf(val, reg_x.z);
  val = fmaxf(val, reg_x.w);
  float max_val = block_reduce_max_f32<NUM_THREADS>(val); // block max

  float4 reg_exp;
  reg_exp.x = (idx + 0 < N) ? expf(reg_x.x - max_val) : 0.0f;
  reg_exp.y = (idx + 1 < N) ? expf(reg_x.y - max_val) : 0.0f;
  reg_exp.z = (idx + 2 < N) ? expf(reg_x.z - max_val) : 0.0f;
  reg_exp.w = (idx + 3 < N) ? expf(reg_x.w - max_val) : 0.0f;

  float exp_val = (reg_exp.x + reg_exp.y + reg_exp.z + reg_exp.w);
  float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val);

  if (idx + 3 < N) {
    float4 reg_y;
    reg_y.x = reg_exp.x / exp_sum;
    reg_y.y = reg_exp.y / exp_sum;
    reg_y.z = reg_exp.z / exp_sum;
    reg_y.w = reg_exp.w / exp_sum;
    FLOAT4(y[idx]) = reg_y;
  }
}

// safe softmax, warp-per-token. One warp owns one token (H elements), so both the
// max and the sum reduce with __shfl_xor only: no shared memory, no __syncthreads.
// WARPS_PER_BLOCK warps are packed per block. Each lane holds H/128 float4 in
// registers, so x is read from global memory exactly once.
// Requires H % 128 == 0. grid(ceil(S / WARPS_PER_BLOCK)), block(WARPS_PER_BLOCK * 32).
template <const int H, const int WARPS_PER_BLOCK>
__global__ void safe_softmax_f32x4_warp_per_token_kernel(const float *__restrict__ x, float *__restrict__ y, int S) {
  constexpr int VEC = 4;
  constexpr int F4_PER_LANE = H / VEC / WARP_SIZE;
  const int warp_id = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  const int token = blockIdx.x * WARPS_PER_BLOCK + warp_id;
  if (token >= S) // uniform per warp, so the full-mask shuffles below stay safe
    return;
  const int row = token * H;

  float4 regs[F4_PER_LANE];
  float local_max = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < F4_PER_LANE; ++i) {
    const int f4 = i * WARP_SIZE + lane; // consecutive lanes read consecutive 16B
    regs[i] = reinterpret_cast<const float4 *>(x + row)[f4];
    local_max = fmaxf(local_max, fmaxf(fmaxf(regs[i].x, regs[i].y), fmaxf(regs[i].z, regs[i].w)));
  }
  const float max_val = warp_reduce_max_f32<WARP_SIZE>(local_max);

  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < F4_PER_LANE; ++i) {
    regs[i].x = expf(regs[i].x - max_val);
    regs[i].y = expf(regs[i].y - max_val);
    regs[i].z = expf(regs[i].z - max_val);
    regs[i].w = expf(regs[i].w - max_val);
    local_sum += (regs[i].x + regs[i].y) + (regs[i].z + regs[i].w);
  }
  const float inv = 1.0f / warp_reduce_sum_f32<WARP_SIZE>(local_sum);

#pragma unroll
  for (int i = 0; i < F4_PER_LANE; ++i) {
    const int f4 = i * WARP_SIZE + lane;
    float4 out;
    out.x = regs[i].x * inv;
    out.y = regs[i].y * inv;
    out.z = regs[i].z * inv;
    out.w = regs[i].w * inv;
    reinterpret_cast<float4 *>(y + row)[f4] = out;
  }
}

template <const int NUM_THREADS = 256>
__global__ void safe_softmax_f16_f32_per_token_kernel(half *x, half *y, int N) {
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;

  float val = (idx < N) ? __half2float(x[idx]) : -FLT_MAX;
  float max_val = block_reduce_max_f32<NUM_THREADS>(val); // block max
  float exp_val = (idx < N) ? expf(val - max_val) : 0.0f;
  float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val); // block sum
  if (idx < N)
    y[idx] = __float2half_rn(exp_val / exp_sum);
}

template <const int NUM_THREADS = 256>
__global__ void safe_softmax_f16x2_f32_per_token_kernel(half *x, half *y, int N) {
  const int tid = threadIdx.x;
  const int idx = (blockIdx.x * blockDim.x + tid) * 2;

  float2 reg_x = __half22float2(HALF2(x[idx]));
  float max_val = -FLT_MAX;
  max_val = ((idx + 0) < N) ? fmaxf(reg_x.x, max_val) : -FLT_MAX;
  max_val = ((idx + 1) < N) ? fmaxf(reg_x.y, max_val) : -FLT_MAX;
  max_val = block_reduce_max_f32<NUM_THREADS>(max_val);

  float2 reg_exp;
  reg_exp.x = ((idx + 0) < N) ? expf(reg_x.x - max_val) : 0.0f;
  reg_exp.y = ((idx + 1) < N) ? expf(reg_x.y - max_val) : 0.0f;

  float exp_val = reg_exp.x + reg_exp.y;
  float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val);

  float2 reg_y;
  reg_y.x = reg_exp.x / exp_sum;
  reg_y.y = reg_exp.y / exp_sum;

  if ((idx + 1) < N)
    HALF2(y[idx]) = __float22half2_rn(reg_y);
}

template <const int NUM_THREADS = 256>
__global__ void safe_softmax_f16x8_pack_f32_per_token_kernel(half *x, half *y, int N) {
  const int tid = threadIdx.x;
  const int idx = (blockIdx.x * blockDim.x + tid) * 8;
  // tempory register(memory), .local space in ptx, addressable
  half pack_x[8], pack_y[8]; // 8x16 bits=128 bits.
  // reinterpret as float4 and load 128 bits in 1 memory issue
  LDST128BITS(pack_x[0]) = LDST128BITS(x[idx]); // load 128 bits

  float max_val = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    max_val = fmaxf(__half2float(pack_x[i]), max_val);
  }
  max_val = block_reduce_max_f32<NUM_THREADS>(max_val);

  // store the exp_vals
  float exp_vals[8] = {0.0f};
  float exp_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float val = __half2float(pack_x[i]);
    float exp_val = ((idx + i) < N) ? expf(val - max_val) : 0.0f;
    exp_vals[i] = exp_val;
    exp_sum += exp_val;
  }
  exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_sum);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    pack_y[i] = __float2half_rn(exp_vals[i] / exp_sum);
  }
  // reinterpret as float4 and store 128 bits in 1 memory issue.
  if ((idx + 7) < N) {
    LDST128BITS(y[idx]) = LDST128BITS(pack_y[0]);
  }
  // TODO: support non 8-multile K here.
}

template <const int NUM_THREADS = 256>
__global__ void online_safe_softmax_f32_per_token_kernel(const float *x, float *y, int N) {
  int local_tid = threadIdx.x;
  int global_tid = blockIdx.x * NUM_THREADS + threadIdx.x;
  const int WARP_NUM = NUM_THREADS / WARP_SIZE;
  int warp_id = local_tid / WARP_SIZE;
  int lane_id = local_tid % WARP_SIZE;
  MD val;
  val.m = global_tid < N ? x[global_tid] : -FLT_MAX;
  val.d = global_tid < N ? 1.0f : 0.0f;

  __shared__ MD shared[WARP_NUM];
  MD res = warp_reduce_md_op<WARP_SIZE>(val);

  if (lane_id == 0)
    shared[warp_id] = res;
  __syncthreads();

  if (local_tid < WARP_SIZE) {
    MD block_res = local_tid < WARP_NUM ? shared[local_tid] : MD{-FLT_MAX, 0.0f};
    block_res = warp_reduce_md_op<WARP_NUM>(block_res);
    if (local_tid == 0)
      shared[0] = block_res;
  }
  __syncthreads();

  MD final_res = shared[0];
  float d_total_inverse = __fdividef(1.0f, final_res.d);
  if (global_tid < N) {
    y[global_tid] = __expf(x[global_tid] - final_res.m) * d_total_inverse;
  }
}

template <const int NUM_THREADS = 256 / 4>
__global__ void online_safe_softmax_f32x4_pack_per_token_kernel(float *x, float *y, int N) {
  int local_tid = threadIdx.x;
  int global_tid = (blockIdx.x * NUM_THREADS + local_tid) * 4;

  const int WARP_NUM = NUM_THREADS / WARP_SIZE;
  int warp_id = local_tid / WARP_SIZE;
  int lane_id = local_tid % WARP_SIZE;
  // compare local max value
  float4 val = FLOAT4((x)[global_tid]);
  float local_m = fmaxf(fmaxf(val.x, val.y), fmaxf(val.z, val.w));
  float local_d = __expf(val.x - local_m) + __expf(val.y - local_m) + __expf(val.z - local_m) + __expf(val.w - local_m);

  MD local_md = {local_m, local_d};
  MD res = warp_reduce_md_op<WARP_SIZE>(local_md);
  __shared__ MD shared[WARP_NUM];

  if (lane_id == 0)
    shared[warp_id] = res;
  __syncthreads();
  // do block reduce
  if (local_tid < WARP_SIZE) {
    MD block_res = local_tid < WARP_NUM ? shared[local_tid] : MD{-FLT_MAX, 0.0f};
    block_res = warp_reduce_md_op<WARP_NUM>(block_res);
    if (local_tid == 0)
      shared[0] = block_res;
  }
  __syncthreads();
  // write back
  MD final_res = shared[0];
  float d_total_inverse = __fdividef(1.0f, final_res.d);
  if (global_tid < N) {
    float4 reg_y;
    reg_y.x = __expf(val.x - final_res.m) * d_total_inverse;
    reg_y.y = __expf(val.y - final_res.m) * d_total_inverse;
    reg_y.z = __expf(val.z - final_res.m) * d_total_inverse;
    reg_y.w = __expf(val.w - final_res.m) * d_total_inverse;
    FLOAT4(y[global_tid]) = reg_y;
  }
}

#define STRINGFY(str) #str
#define TORCH_BINDING_COMMON_EXTENSION(func) m.def(STRINGFY(func), &func, STRINGFY(func));

#define CHECK_TORCH_TENSOR_DTYPE(T, th_type)                                                                           \
  if (((T).options().dtype() != (th_type))) {                                                                          \
    std::cout << "Tensor Info:" << (T).options() << std::endl;                                                         \
    throw std::runtime_error("values must be " #th_type);                                                              \
  }

#define CHECK_TORCH_TENSOR_SHAPE(T1, T2)                                                                               \
  assert((T1).dim() == (T2).dim());                                                                                    \
  for (int i = 0; i < (T1).dim(); ++i) {                                                                               \
    if ((T2).size(i) != (T1).size(i)) {                                                                                \
      throw std::runtime_error("Tensor size mismatch!");                                                               \
    }                                                                                                                  \
  }

#define LAUNCH_SOFTMAX_F32_PER_TOKEN_KERNEL(H)                                                                         \
  softmax_f32_per_token_kernel<(H)>                                                                                    \
      <<<grid, block>>>(reinterpret_cast<float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), N);

#define DISPATCH_SOFTMAX_F32_PER_TOKEN_KERNEL(S, H)                                                                    \
  dim3 block((H));                                                                                                     \
  dim3 grid((S));                                                                                                      \
  switch ((H)) {                                                                                                       \
  case 32:                                                                                                             \
    LAUNCH_SOFTMAX_F32_PER_TOKEN_KERNEL(32)                                                                            \
    break;                                                                                                             \
  case 64:                                                                                                             \
    LAUNCH_SOFTMAX_F32_PER_TOKEN_KERNEL(64)                                                                            \
    break;                                                                                                             \
  case 128:                                                                                                            \
    LAUNCH_SOFTMAX_F32_PER_TOKEN_KERNEL(128)                                                                           \
    break;                                                                                                             \
  case 256:                                                                                                            \
    LAUNCH_SOFTMAX_F32_PER_TOKEN_KERNEL(256)                                                                           \
    break;                                                                                                             \
  case 512:                                                                                                            \
    LAUNCH_SOFTMAX_F32_PER_TOKEN_KERNEL(512)                                                                           \
    break;                                                                                                             \
  case 1024:                                                                                                           \
    LAUNCH_SOFTMAX_F32_PER_TOKEN_KERNEL(1024)                                                                          \
    break;                                                                                                             \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/256/512/1024");                                                   \
    break;                                                                                                             \
  }

#define LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(H)                                                                       \
  softmax_f32x4_per_token_kernel<(H) / 4>                                                                              \
      <<<grid, block>>>(reinterpret_cast<float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), N);

#define DISPATCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(S, H)                                                                  \
  const int NT = (H) / 4;                                                                                              \
  dim3 block(NT);                                                                                                      \
  dim3 grid(S);                                                                                                        \
  switch ((H)) {                                                                                                       \
  case 32:                                                                                                             \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(32) break;                                                                   \
  case 64:                                                                                                             \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(64) break;                                                                   \
  case 128:                                                                                                            \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(128) break;                                                                  \
  case 256:                                                                                                            \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(256) break;                                                                  \
  case 512:                                                                                                            \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(512) break;                                                                  \
  case 1024:                                                                                                           \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(1024) break;                                                                 \
  case 2048:                                                                                                           \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(2048) break;                                                                 \
  case 4096:                                                                                                           \
    LAUNCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(4096) break;                                                                 \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/.../1024*4");                                                     \
    break;                                                                                                             \
  }

// safe softmax per token
#define LAUNCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(H)                                                                    \
  safe_softmax_f32_per_token_kernel<(H)>                                                                               \
      <<<grid, block>>>(reinterpret_cast<float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), N);

#define DISPATCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(S, H)                                                               \
  dim3 block((H));                                                                                                     \
  dim3 grid(S);                                                                                                        \
  switch ((H)) {                                                                                                       \
  case 32:                                                                                                             \
    LAUNCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(32) break;                                                                \
  case 64:                                                                                                             \
    LAUNCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(64) break;                                                                \
  case 128:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(128) break;                                                               \
  case 256:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(256) break;                                                               \
  case 512:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(512) break;                                                               \
  case 1024:                                                                                                           \
    LAUNCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(1024) break;                                                              \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/256/512/1024");                                                   \
    break;                                                                                                             \
  }

#define LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(H)                                                                  \
  safe_softmax_f32x4_per_token_kernel<(H) / 4>                                                                         \
      <<<grid, block>>>(reinterpret_cast<float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), N);

#define DISPATCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(S, H)                                                             \
  const int NT = (H) / 4;                                                                                              \
  dim3 block(NT);                                                                                                      \
  dim3 grid((S));                                                                                                      \
  switch (H) {                                                                                                         \
  case 32:                                                                                                             \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(32) break;                                                              \
  case 64:                                                                                                             \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(64) break;                                                              \
  case 128:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(128) break;                                                             \
  case 256:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(256) break;                                                             \
  case 512:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(512) break;                                                             \
  case 1024:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(1024) break;                                                            \
  case 2048:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(2048) break;                                                            \
  case 4096:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(4096) break;                                                            \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/.../1024*4");                                                     \
    break;                                                                                                             \
  }

#define LAUNCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(H)                                                                \
  safe_softmax_f16_f32_per_token_kernel<(H)>                                                                           \
      <<<grid, block>>>(reinterpret_cast<half *>(x.data_ptr()), reinterpret_cast<half *>(y.data_ptr()), N);

#define DISPATCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(S, H)                                                           \
  dim3 block((H));                                                                                                     \
  dim3 grid((S));                                                                                                      \
  switch (H) {                                                                                                         \
  case 32:                                                                                                             \
    LAUNCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(32) break;                                                            \
  case 64:                                                                                                             \
    LAUNCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(64) break;                                                            \
  case 128:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(128) break;                                                           \
  case 256:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(256) break;                                                           \
  case 512:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(512) break;                                                           \
  case 1024:                                                                                                           \
    LAUNCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(1024) break;                                                          \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/.../1024");                                                       \
    break;                                                                                                             \
  }

#define LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(H)                                                              \
  safe_softmax_f16x2_f32_per_token_kernel<(H) / 2>                                                                     \
      <<<grid, block>>>(reinterpret_cast<half *>(x.data_ptr()), reinterpret_cast<half *>(y.data_ptr()), N);

#define DISPATCH_SATE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(S, H)                                                         \
  const int NT = (H) / 2;                                                                                              \
  dim3 block(NT);                                                                                                      \
  dim3 grid((S));                                                                                                      \
  switch (H) {                                                                                                         \
  case 32:                                                                                                             \
    LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(32) break;                                                          \
  case 64:                                                                                                             \
    LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(64) break;                                                          \
  case 128:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(128) break;                                                         \
  case 256:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(256) break;                                                         \
  case 512:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(512) break;                                                         \
  case 1024:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(1024) break;                                                        \
  case 2048:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(2048) break;                                                        \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/.../1024*2");                                                     \
    break;                                                                                                             \
  }

#define LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(H)                                                         \
  safe_softmax_f16x8_pack_f32_per_token_kernel<(H) / 8>                                                                \
      <<<grid, block>>>(reinterpret_cast<half *>(x.data_ptr()), reinterpret_cast<half *>(y.data_ptr()), N);

#define DISPATCH_SATE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(S, H)                                                    \
  const int NT = (H) / 8;                                                                                              \
  dim3 block(NT);                                                                                                      \
  dim3 grid((S));                                                                                                      \
  switch (H) {                                                                                                         \
  case 32:                                                                                                             \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(32) break;                                                     \
  case 64:                                                                                                             \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(64) break;                                                     \
  case 128:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(128) break;                                                    \
  case 256:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(256) break;                                                    \
  case 512:                                                                                                            \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(512) break;                                                    \
  case 1024:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(1024) break;                                                   \
  case 2048:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(2048) break;                                                   \
  case 4096:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(4096) break;                                                   \
  case 8192:                                                                                                           \
    LANUCH_SAFE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(8192) break;                                                   \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/.../1024*8");                                                     \
    break;                                                                                                             \
  }

// warp-per-token launcher (方案1). WARPS_PER_BLOCK fixed at 8 -> block=256.
// requires H % 128 == 0.
#define LAUNCH_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(H)                                                                  \
  softmax_f32x4_warp_per_token_kernel<(H), 8>                                                                          \
      <<<grid, block>>>(reinterpret_cast<float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), S);

#define DISPATCH_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(S, H)                                                             \
  constexpr int WPB = 8;                                                                                               \
  dim3 block(WPB * 32);                                                                                                \
  dim3 grid(((S) + WPB - 1) / WPB);                                                                                    \
  switch ((H)) {                                                                                                       \
  case 128:                                                                                                            \
    LAUNCH_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(128) break;                                                             \
  case 256:                                                                                                            \
    LAUNCH_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(256) break;                                                             \
  case 512:                                                                                                            \
    LAUNCH_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(512) break;                                                             \
  case 1024:                                                                                                           \
    LAUNCH_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(1024) break;                                                            \
  default:                                                                                                             \
    throw std::runtime_error("warp_per_token only supports H in {128,256,512,1024} (H%128==0)");                       \
    break;                                                                                                             \
  }

// online softmax per token
#define LAUNCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(H)                                                                  \
  online_safe_softmax_f32_per_token_kernel<(H)>                                                                        \
      <<<grid, block>>>(reinterpret_cast<float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), N);

#define DISPATCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(S, H)                                                             \
  dim3 block((H));                                                                                                     \
  dim3 grid((S));                                                                                                      \
  switch ((H)) {                                                                                                       \
  case 32:                                                                                                             \
    LAUNCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(32)                                                                     \
    break;                                                                                                             \
  case 64:                                                                                                             \
    LAUNCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(64)                                                                     \
    break;                                                                                                             \
  case 128:                                                                                                            \
    LAUNCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(128)                                                                    \
    break;                                                                                                             \
  case 256:                                                                                                            \
    LAUNCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(256)                                                                    \
    break;                                                                                                             \
  case 512:                                                                                                            \
    LAUNCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(512)                                                                    \
    break;                                                                                                             \
  case 1024:                                                                                                           \
    LAUNCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(1024)                                                                   \
    break;                                                                                                             \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/256/512/1024");                                                   \
    break;                                                                                                             \
  }

#define LAUNCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(H)                                                               \
  online_safe_softmax_f32x4_pack_per_token_kernel<(H / 4)>                                                             \
      <<<grid, block>>>(reinterpret_cast<float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), N);

#define DISPATCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(S, H)                                                          \
  dim3 block((H / 4));                                                                                                 \
  dim3 grid((S));                                                                                                      \
  switch ((H)) {                                                                                                       \
  case 128:                                                                                                            \
    LAUNCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(128) break;                                                          \
  case 256:                                                                                                            \
    LAUNCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(256) break;                                                          \
  case 512:                                                                                                            \
    LAUNCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(512) break;                                                          \
  case 1024:                                                                                                           \
    LAUNCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(1024) break;                                                         \
  case 2048:                                                                                                           \
    LAUNCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(2048) break;                                                         \
  case 4096:                                                                                                           \
    LAUNCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(4096) break;                                                         \
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/256/512/1024/2048/4096");                                         \
    break;                                                                                                             \
  }

// void softmax_f32x4_warp_per_token(torch::Tensor x, torch::Tensor y) {
//   CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
//   CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
//   CHECK_TORCH_TENSOR_SHAPE(x, y)
//   const int S = x.size(0); // seqlens
//   const int H = x.size(1); // head size / kv_len
//   DISPATCH_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(S, H)
// }

// per token fp32
void softmax_f32_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size / kv_len
  const int N = S * H;
  DISPATCH_SOFTMAX_F32_PER_TOKEN_KERNEL(S, H)
}

void softmax_f32x4_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size / kv_len
  const int N = S * H;
  DISPATCH_SOFTMAX_F32x4_PER_TOKEN_KERNEL(S, H)
}

void safe_softmax_f32_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size / kv_len
  const int N = S * H;
  DISPATCH_SAFE_SOFTMAX_F32_PER_TOKEN_KERNEL(S, H)
}

void safe_softmax_f32x4_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size/kv_len
  const int N = S * H;
  DISPATCH_SAFE_SOFTMAX_F32x4_PER_TOKEN_KERNEL(S, H)
}

// safe softmax, warp-per-token. WARPS_PER_BLOCK=8 -> block=256. Requires H % 128 == 0.
#define LAUNCH_SAFE_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(H)                                                             \
  safe_softmax_f32x4_warp_per_token_kernel<(H), SAFE_WPB>                                                              \
      <<<grid, block>>>(reinterpret_cast<const float *>(x.data_ptr()), reinterpret_cast<float *>(y.data_ptr()), S);

#define DISPATCH_SAFE_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(S, H)                                                        \
  constexpr int SAFE_WPB = 8;                                                                                          \
  dim3 block(SAFE_WPB * WARP_SIZE);                                                                                    \
  dim3 grid(((S) + SAFE_WPB - 1) / SAFE_WPB);                                                                          \
  switch ((H)) {                                                                                                       \
  case 128:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(128) break;                                                        \
  case 256:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(256) break;                                                        \
  case 512:                                                                                                            \
    LAUNCH_SAFE_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(512) break;                                                        \
  case 1024:                                                                                                           \
    LAUNCH_SAFE_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(1024) break;                                                       \
  default:                                                                                                             \
    throw std::runtime_error("safe warp_per_token only supports H in {128,256,512,1024}");                             \
    break;                                                                                                             \
  }

void safe_softmax_f32x4_warp_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size/kv_len
  DISPATCH_SAFE_SOFTMAX_F32x4_WARP_PER_TOKEN_KERNEL(S, H)
}

// 实验入口：WARPS_PER_BLOCK 在运行时选择，用于扫描 block 大小对 waves/占用/尾波的影响。
template <const int H, const int WPB>
static void launch_safe_warp_per_token(const float *x, float *y, int S) {
  dim3 block(WPB * WARP_SIZE);
  dim3 grid((S + WPB - 1) / WPB);
  safe_softmax_f32x4_warp_per_token_kernel<H, WPB><<<grid, block>>>(x, y, S);
}

template <const int H>
static void dispatch_safe_warp_per_token_wpb(const float *x, float *y, int S, int wpb) {
  switch (wpb) {
  case 1:
    launch_safe_warp_per_token<H, 1>(x, y, S);
    break;
  case 2:
    launch_safe_warp_per_token<H, 2>(x, y, S);
    break;
  case 4:
    launch_safe_warp_per_token<H, 4>(x, y, S);
    break;
  case 8:
    launch_safe_warp_per_token<H, 8>(x, y, S);
    break;
  case 16:
    launch_safe_warp_per_token<H, 16>(x, y, S);
    break;
  case 32:
    launch_safe_warp_per_token<H, 32>(x, y, S);
    break;
  default:
    throw std::runtime_error("wpb must be one of {1,2,4,8,16,32}");
  }
}

void safe_softmax_f32x4_warp_per_token_wpb(torch::Tensor x, torch::Tensor y, int wpb) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0);
  const int H = x.size(1);
  const float *xp = reinterpret_cast<const float *>(x.data_ptr());
  float *yp = reinterpret_cast<float *>(y.data_ptr());
  switch (H) {
  case 128:
    dispatch_safe_warp_per_token_wpb<128>(xp, yp, S, wpb);
    break;
  case 256:
    dispatch_safe_warp_per_token_wpb<256>(xp, yp, S, wpb);
    break;
  case 512:
    dispatch_safe_warp_per_token_wpb<512>(xp, yp, S, wpb);
    break;
  case 1024:
    dispatch_safe_warp_per_token_wpb<1024>(xp, yp, S, wpb);
    break;
  default:
    throw std::runtime_error("safe warp_per_token only supports H in {128,256,512,1024}");
  }
}

// per token fp16
void safe_softmax_f16_f32_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kHalf)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kHalf)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0);
  const int H = x.size(1);
  const int N = S * H;
  DISPATCH_SAFE_SOFTMAX_F16_F32_PER_TOKEN_KERNEL(S, H)
}

void safe_softmax_f16x2_f32_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kHalf)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kHalf)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size/kv_len
  const int N = S * H;
  DISPATCH_SATE_SOFTMAX_F16x2_F32_PER_TOKEN_KERNEL(S, H)
}

void safe_softmax_f16x8_pack_f32_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kHalf)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kHalf)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size/kv_len
  const int N = S * H;
  DISPATCH_SATE_SOFTMAX_F16x8_PACK_F32_PER_TOKEN_KERNEL(S, H)
}

void online_safe_softmax_f32_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size/kv_len
  const int N = S * H;
  DISPATCH_ONLINE_SOFTMAX_F32_PER_TOKEN_KERNEL(S, H)
}

void online_safe_softmax_f32x4_pack_per_token(torch::Tensor x, torch::Tensor y) {
  CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
  CHECK_TORCH_TENSOR_SHAPE(x, y)
  const int S = x.size(0); // seqlens
  const int H = x.size(1); // head size/kv_len
  const int N = S * H;
  DISPATCH_ONLINE_SOFTMAX_F32x4_PACK_TOKEN_KERNEL(S, H)
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  TORCH_BINDING_COMMON_EXTENSION(softmax_f32_per_token)
  TORCH_BINDING_COMMON_EXTENSION(softmax_f32x4_per_token)
  // TORCH_BINDING_COMMON_EXTENSION(softmax_f32x4_warp_per_token)
  TORCH_BINDING_COMMON_EXTENSION(safe_softmax_f32_per_token)
  TORCH_BINDING_COMMON_EXTENSION(safe_softmax_f32x4_per_token)
  TORCH_BINDING_COMMON_EXTENSION(safe_softmax_f32x4_warp_per_token)
  TORCH_BINDING_COMMON_EXTENSION(safe_softmax_f32x4_warp_per_token_wpb)
  TORCH_BINDING_COMMON_EXTENSION(safe_softmax_f16_f32_per_token)
  TORCH_BINDING_COMMON_EXTENSION(safe_softmax_f16x2_f32_per_token)
  TORCH_BINDING_COMMON_EXTENSION(safe_softmax_f16x8_pack_f32_per_token)
  TORCH_BINDING_COMMON_EXTENSION(online_safe_softmax_f32_per_token)
  TORCH_BINDING_COMMON_EXTENSION(online_safe_softmax_f32x4_pack_per_token)
}