"""Row-wise BF16 Softmax implemented with CuTe DSL."""

import operator

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import from_dlpack

ROWS_PER_BLOCK = 4
LANES_PER_WARP = 32
VALUES_PER_PACK = 8
COLUMNS_PER_TILE = LANES_PER_WARP * VALUES_PER_PACK
TILE_SHAPE = (ROWS_PER_BLOCK, COLUMNS_PER_TILE)
LOG2_E = 1.4426950408889634
SUPPORTED_COLUMNS = (256, 512, 1024, 2048)


@cute.kernel
def softmax_kernel(
    x: cute.Tensor,
    y: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    columns: cutlass.Constexpr[int],
):
    thread_id, _, _ = cute.arch.thread_idx()
    block_id, _, _ = cute.arch.block_idx()
    row = block_id * ROWS_PER_BLOCK + thread_id // LANES_PER_WARP
    thread_copy = tiled_copy.get_slice(thread_id)
    packs_per_lane = columns // COLUMNS_PER_TILE
    values_per_lane = packs_per_lane * VALUES_PER_PACK

    if row < x.shape[0]:
        values = cute.make_rmem_tensor(values_per_lane, cutlass.Float32)
        lane_max = cutlass.Float32(-float("inf"))

        for tile in cutlass.range_constexpr(packs_per_lane):
            source = thread_copy.partition_S(cute.local_tile(x, TILE_SHAPE, (block_id, tile)))
            packet = cute.make_rmem_tensor_like(source)
            cute.copy(tiled_copy, source, packet)
            packet_flat = cute.make_tensor(packet.iterator, cute.make_layout(VALUES_PER_PACK))

            for element in cutlass.range_constexpr(VALUES_PER_PACK):
                value = cutlass.Float32(packet_flat[element])
                values[tile * VALUES_PER_PACK + element] = value
                lane_max = cute.arch.fmax(lane_max, value)

        row_max = cute.arch.warp_reduction(lane_max, cute.arch.fmax)
        lane_sum = cutlass.Float32(0.0)
        for element in cutlass.range_constexpr(values_per_lane):
            arg = (values[element] - row_max) * cutlass.Float32(LOG2_E)
            numerator = cute.arch.inline_ptx(
                "ex2.approx.ftz.f32 {$w0}, {$r0};",
                write_only_types=[cutlass.Float32],
                read_only_args=[arg],
                has_side_effects=False,
            )
            values[element] = numerator
            lane_sum = lane_sum + numerator

        row_sum = cute.arch.warp_reduction(lane_sum, operator.add)
        inverse_sum = cute.arch.inline_ptx(
            "rcp.approx.ftz.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[row_sum],
            has_side_effects=False,
        )

        for tile in cutlass.range_constexpr(packs_per_lane):
            destination = thread_copy.partition_D(cute.local_tile(y, TILE_SHAPE, (block_id, tile)))
            packet = cute.make_rmem_tensor_like(destination)
            packet_flat = cute.make_tensor(packet.iterator, cute.make_layout(VALUES_PER_PACK))

            for element in cutlass.range_constexpr(VALUES_PER_PACK):
                value = values[tile * VALUES_PER_PACK + element] * inverse_sum
                packet_flat[element] = cutlass.BFloat16(value)

            cute.copy(tiled_copy, packet, destination)


@cute.jit
def launch_softmax(
    x: cute.Tensor,
    y: cute.Tensor,
    columns: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
    )
    thread_layout = cute.make_layout(
        (ROWS_PER_BLOCK, LANES_PER_WARP),
        stride=(LANES_PER_WARP, 1),
    )
    value_layout = cute.make_layout((1, VALUES_PER_PACK))
    tiled_copy = cute.make_tiled_copy_tv(atom, thread_layout, value_layout)
    softmax_kernel(x, y, tiled_copy, columns).launch(
        grid=(cute.ceil_div(x.shape[0], ROWS_PER_BLOCK), 1, 1),
        block=(ROWS_PER_BLOCK * LANES_PER_WARP, 1, 1),
        stream=stream,
    )


def prepare(x, y, stream_ptr):
    """Compile and bind a launch to torch buffers and their CUDA stream."""
    import torch

    if (
        x.ndim != 2 or x.shape != y.shape
        or x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16
        or not x.is_cuda or x.device != y.device
        or not x.is_contiguous() or not y.is_contiguous()
    ):
        raise ValueError("Expected matching contiguous BF16 [M, N] tensors on one CUDA device.")
    if x.shape[1] not in SUPPORTED_COLUMNS or not 1 <= x.numel() <= 2**31 - 1:
        raise ValueError(f"N must be in {SUPPORTED_COLUMNS} and M*N must fit positive int32.")
    src, dst = x.data_ptr(), y.data_ptr()
    if src % 16 or dst % 16 or abs(src - dst) < 2 * x.numel():
        raise ValueError("The input and output buffers must be 16-byte aligned and disjoint.")

    x_view = from_dlpack(x, assumed_align=16)
    y_view = from_dlpack(y, assumed_align=16)
    stream = cuda.CUstream(stream_ptr)
    compiled = cute.compile(launch_softmax, x_view, y_view, x.shape[1], stream)

    def run():
        compiled(x_view, y_view, stream)

    return run
