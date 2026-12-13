#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <cstdint>

template <int N>
__global__ void softmax_block_per_row(const __nv_bfloat16* x, __nv_bfloat16* y) {
    constexpr int THREADS = 128;
    constexpr int ITEMS = (N + THREADS - 1) / THREADS;
    __shared__ float reduction[THREADS];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float values[ITEMS];
    float local_max = -CUDART_INF_F;

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = tid + i * THREADS;
        if (col < N) {
            const float value = __bfloat162float(x[row * N + col]);
            values[i] = value;
            local_max = fmaxf(local_max, value);
        }
    }

    reduction[tid] = local_max;
    __syncthreads();
    for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
        if (tid < offset) reduction[tid] = fmaxf(reduction[tid], reduction[tid + offset]);
        __syncthreads();
    }
    const float row_max = reduction[0];

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = tid + i * THREADS;
        if (col < N) {
            values[i] = expf(values[i] - row_max);
            local_sum += values[i];
        }
    }
    reduction[tid] = local_sum;
    __syncthreads();
    for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
        if (tid < offset) reduction[tid] += reduction[tid + offset];
        __syncthreads();
    }
    const float inverse_sum = 1.0f / reduction[0];

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = tid + i * THREADS;
        if (col < N) y[row * N + col] = __float2bfloat16_rn(values[i] * inverse_sum);
    }
}

extern "C" int bf16_softmax_block_per_row(
    const void* input, void* output, int rows, int columns, void* stream_handle
) {
    if (rows <= 0 || !input || !output) return cudaErrorInvalidValue;
    const auto* x = static_cast<const __nv_bfloat16*>(input);
    auto* y = static_cast<__nv_bfloat16*>(output);
    const auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    switch (columns) {
        case 256: softmax_block_per_row<256><<<rows, 128, 0, stream>>>(x, y); break;
        case 512: softmax_block_per_row<512><<<rows, 128, 0, stream>>>(x, y); break;
        case 1024: softmax_block_per_row<1024><<<rows, 128, 0, stream>>>(x, y); break;
        case 2048: softmax_block_per_row<2048><<<rows, 128, 0, stream>>>(x, y); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
extern "C" const char* bf16_softmax_block_per_row_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
