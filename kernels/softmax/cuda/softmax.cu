#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
constexpr int kRowsPerBlock = 4;
constexpr int kLanesPerWarp = 32;
constexpr int kValuesPerPack = 8;
constexpr int kColumnsPerTile = kLanesPerWarp * kValuesPerPack;
constexpr float kLog2E = 0x1.715476p+0f;
constexpr unsigned kFullWarp = 0xffffffffu;

__device__ __forceinline__ float exp2_approx(float value) {
    float result;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}
__device__ __forceinline__ float reciprocal_approx(float value) {
    float result;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}
template <bool Max>
__device__ __forceinline__ float warp_reduce(float value) {
    #pragma unroll
    for (int delta = kLanesPerWarp / 2; delta > 0; delta >>= 1) {
        const float other = __shfl_xor_sync(kFullWarp, value, delta);
        if constexpr (Max) value = fmaxf(value, other);
        else value += other;
    }
    return value;
}
__device__ __forceinline__ float unpack_bf16(unsigned bits) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits)));
}
__device__ __forceinline__ unsigned pack_bf16(float low, float high) {
    const __nv_bfloat162_raw pair = __floats2bfloat162_rn(low, high);
    return static_cast<unsigned>(pair.x) | (static_cast<unsigned>(pair.y) << 16);
}
__device__ __forceinline__ uint4 load_pack(const uint4* address) {
    uint4 packet;
    asm("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(packet.x), "=r"(packet.y), "=r"(packet.z), "=r"(packet.w)
        : "l"(address) : "memory");
    return packet;
}
template <int Columns>
__global__ void softmax_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, int rows) {
    constexpr int kPacksPerLane = Columns / kColumnsPerTile;
    constexpr int kValuesPerLane = kPacksPerLane * kValuesPerPack;
    constexpr int kPacksPerRow = Columns / kValuesPerPack;
    const int row = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanesPerWarp;
    const int lane = threadIdx.x % kLanesPerWarp;
    if (row >= rows) return;

    const uint4* input_packs = x + static_cast<std::int64_t>(row) * kPacksPerRow;
    uint4* output_packs = y + static_cast<std::int64_t>(row) * kPacksPerRow;
    float values[kValuesPerLane];
    float lane_max = -CUDART_INF_F;

    #pragma unroll
    for (int tile = 0; tile < kPacksPerLane; ++tile) {
        const uint4 packet = load_pack(input_packs + tile * kLanesPerWarp + lane);
        const unsigned words[4] = {packet.x, packet.y, packet.z, packet.w};
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            const int index = tile * kValuesPerPack + 2 * word;
            const float low = unpack_bf16(words[word]);
            const float high = unpack_bf16(words[word] >> 16);
            values[index] = low;
            values[index + 1] = high;
            lane_max = fmaxf(lane_max, low);
            lane_max = fmaxf(lane_max, high);
        }
    }

    const float row_max = warp_reduce<true>(lane_max);
    float lane_sum = 0.0f;
    #pragma unroll
    for (int element = 0; element < kValuesPerLane; ++element) {
        const float value = exp2_approx((values[element] - row_max) * kLog2E);
        values[element] = value;
        lane_sum += value;
    }
    const float inverse_sum = reciprocal_approx(warp_reduce<false>(lane_sum));

    #pragma unroll
    for (int tile = 0; tile < kPacksPerLane; ++tile) {
        const int base = tile * kValuesPerPack;
        uint4 packet;
        packet.x = pack_bf16(values[base] * inverse_sum, values[base + 1] * inverse_sum);
        packet.y = pack_bf16(values[base + 2] * inverse_sum, values[base + 3] * inverse_sum);
        packet.z = pack_bf16(values[base + 4] * inverse_sum, values[base + 5] * inverse_sum);
        packet.w = pack_bf16(values[base + 6] * inverse_sum, values[base + 7] * inverse_sum);
        output_packs[tile * kLanesPerWarp + lane] = packet;
    }
}
}  // namespace

extern "C" int bf16_softmax_cuda(
    const void* input, void* output, int rows, int columns, void* stream_handle
) {
    const auto src_address = reinterpret_cast<std::uintptr_t>(input);
    const auto dst_address = reinterpret_cast<std::uintptr_t>(output);
    const auto elements = static_cast<std::int64_t>(rows) * columns;
    if (rows <= 0 || columns <= 0 || elements > INT32_MAX ||
        input == nullptr || output == nullptr || src_address % 16 || dst_address % 16) {
        return cudaErrorInvalidValue;
    }
    const auto distance = src_address > dst_address ?
        src_address - dst_address : dst_address - src_address;
    if (distance < static_cast<std::uint64_t>(elements) * 2) return cudaErrorInvalidValue;

    const auto* x = static_cast<const uint4*>(input);
    auto* y = static_cast<uint4*>(output);
    const int blocks = (rows - 1) / kRowsPerBlock + 1;
    const int threads = kRowsPerBlock * kLanesPerWarp;
    const auto stream = reinterpret_cast<cudaStream_t>(stream_handle);

    switch (columns) {
        case 256: softmax_kernel<256><<<blocks, threads, 0, stream>>>(x, y, rows); break;
        case 512: softmax_kernel<512><<<blocks, threads, 0, stream>>>(x, y, rows); break;
        case 1024: softmax_kernel<1024><<<blocks, threads, 0, stream>>>(x, y, rows); break;
        case 2048: softmax_kernel<2048><<<blocks, threads, 0, stream>>>(x, y, rows); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
extern "C" const char* bf16_softmax_cuda_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
