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

template <const int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
  for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, mask);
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

// ---------------------------------------------------------------------------
// 方案1: warp-per-token. One warp (32 threads) owns one token (H elements).
// Reduction is a pure __shfl_xor within the warp -> no shared memory, no
// __syncthreads. Pack WARPS_PER_BLOCK warps per block to restore occupancy.
// Each lane handles H/32 elements via float4. Requires H % 128 == 0.
// grid(S / WARPS_PER_BLOCK), block(WARPS_PER_BLOCK * 32).
// ---------------------------------------------------------------------------
template <const int H, const int WARPS_PER_BLOCK>
__global__ void softmax_f32x4_warp_per_token_kernel(float *x, float *y, int S) {
  constexpr int VEC = 4;
  constexpr int F4_PER_ROW = H / VEC;                 // float4 groups per row
  constexpr int F4_PER_LANE = F4_PER_ROW / WARP_SIZE; // float4 groups per lane
  const int warp_id = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  const int token = blockIdx.x * WARPS_PER_BLOCK + warp_id;
  if (token >= S)
    return;
  const int row = token * H;

  float4 regs[F4_PER_LANE];
  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < F4_PER_LANE; ++i) {
    const int f4 = i * WARP_SIZE + lane; // coalesced across the warp each iter
    regs[i] = FLOAT4(x[row + f4 * VEC]);
    regs[i].x = expf(regs[i].x);
    regs[i].y = expf(regs[i].y);
    regs[i].z = expf(regs[i].z);
    regs[i].w = expf(regs[i].w);
    local_sum += regs[i].x + regs[i].y + regs[i].z + regs[i].w;
  }
  // butterfly reduction leaves the full sum in every lane (no broadcast needed)
  const float exp_sum = warp_reduce_sum_f32<WARP_SIZE>(local_sum);
  const float inv = 1.0f / exp_sum;
#pragma unroll
  for (int i = 0; i < F4_PER_LANE; ++i) {
    const int f4 = i * WARP_SIZE + lane;
    float4 reg_y;
    reg_y.x = regs[i].x * inv;
    reg_y.y = regs[i].y * inv;
    reg_y.z = regs[i].z * inv;
    reg_y.w = regs[i].w * inv;
    FLOAT4(y[row + f4 * VEC]) = reg_y;
  }
}

// ---------------------------------------------------------------------------
// 方案2: multiple tokens per block. Keep the block-reduce structure but let one
// large block process TOKENS_PER_BLOCK tokens; each token is owned by its own
// group of H/4 threads that reduce independently via a per-group shared slot.
// This raises occupancy vs the 64-thread float4 block without changing the
// algorithm. Each thread handles 4 elements via float4. Requires H % 128 == 0.
// grid(S / TOKENS_PER_BLOCK), block(TOKENS_PER_BLOCK * H/4).
// ---------------------------------------------------------------------------
template <const int H, const int TOKENS_PER_BLOCK>
__global__ void softmax_f32x4_multi_token_kernel(float *x, float *y, int S) {
  constexpr int VEC = 4;
  constexpr int THREADS_PER_TOKEN = H / VEC;                     // e.g. 64
  constexpr int WARPS_PER_TOKEN = THREADS_PER_TOKEN / WARP_SIZE; // e.g. 2
  const int tid = threadIdx.x;
  const int group = tid / THREADS_PER_TOKEN; // which token within the block
  const int ltid = tid % THREADS_PER_TOKEN;  // lane within the token's group
  const int token = blockIdx.x * TOKENS_PER_BLOCK + group;
  const int lane = ltid % WARP_SIZE;
  const int warp = ltid / WARP_SIZE;

  __shared__ float smem[TOKENS_PER_BLOCK][WARPS_PER_TOKEN];

  const int row = token * H;
  float4 reg_x = FLOAT4(x[row + ltid * VEC]);
  float4 reg_exp;
  reg_exp.x = expf(reg_x.x);
  reg_exp.y = expf(reg_x.y);
  reg_exp.z = expf(reg_x.z);
  reg_exp.w = expf(reg_x.w);
  float local = reg_exp.x + reg_exp.y + reg_exp.z + reg_exp.w;

  // reduce within this token's group only
  float v = warp_reduce_sum_f32<WARP_SIZE>(local);
  if (lane == 0)
    smem[group][warp] = v;
  __syncthreads();

  float exp_sum = 0.0f;
#pragma unroll
  for (int w = 0; w < WARPS_PER_TOKEN; ++w)
    exp_sum += smem[group][w];
  const float inv = 1.0f / exp_sum;

  float4 reg_y;
  reg_y.x = reg_exp.x * inv;
  reg_y.y = reg_exp.y * inv;
  reg_y.z = reg_exp.z * inv;
  reg_y.w = reg_exp.w * inv;
  FLOAT4(y[row + ltid * VEC]) = reg_y;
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
  default:                                                                                                             \
    throw std::runtime_error("only support H: 64/128/.../1024*4");                                                     \
    break;                                                                                                             \
  }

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  TORCH_BINDING_COMMON_EXTENSION(softmax_f32_per_token)
  TORCH_BINDING_COMMON_EXTENSION(softmax_f32x4_per_token)
}