import torch
import triton
import triton.language as tl

from flag_blas import runtime
from flag_blas.ops.level3.group_gemm import grouped_launch
from flag_blas.utils import libentry, libtuner
from flag_blas.utils import triton_lang_extension as tle


@libentry()
@libtuner(configs=runtime.get_tuned_config("group_bfgemm"), key=["M", "N", "K"])
@triton.jit
def grouped_bfgemm_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    group_size,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    tile_idx = tle.program_id(0)
    total_grid = tle.num_programs(0)
    last_problem_end = tile_idx * 0
    group_start = (tile_idx * 0).to(tl.int64)
    a_descriptor = tl.make_tensor_descriptor(
        group_A,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_M, BLOCK_K],
    )
    for group_idx in range(group_size):
        group_end = tl.load(group_list + group_idx).to(tl.int64)
        group_m = group_end - group_start

        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles

        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(
                    tile_idx_in_gemm,
                    group_m,
                    N,
                    BLOCK_M,
                    BLOCK_N,
                    GROUP_M,
                )

                row_start = group_start + tile_m_idx * BLOCK_M
                local_m = tile_m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_m = group_start + local_m
                offs_n = tile_n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)
                mask_m = local_m < group_m
                mask_n = offs_n < N

                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, tl.cdiv(K, BLOCK_K)):
                    k_offsets = k * BLOCK_K + offs_k
                    mask_k = k_offsets < K
                    b_ptrs = (
                        group_B
                        + group_idx * K * N
                        + k_offsets[:, None] * N
                        + offs_n[None, :]
                    )
                    if K % BLOCK_K == 0:
                        a = tl.load_tensor_descriptor(
                            a_descriptor,
                            [
                                row_start.to(tl.int32),
                                k * BLOCK_K,
                            ],
                        )
                    else:
                        a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                        a = tl.load(
                            a_ptrs,
                            mask=mask_m[:, None] & mask_k[None, :],
                            other=0.0,
                        )
                    b = tl.load(
                        b_ptrs,
                        mask=mask_k[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)

                out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                tl.store(
                    out_ptrs,
                    accumulator.to(tl.bfloat16),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                tile_idx += total_grid

        last_problem_end = current_problem_end
        group_start = group_end


@libentry()
@libtuner(configs=runtime.get_tuned_config("group_hgemm"), key=["M", "N", "K"])
@triton.jit
def grouped_hgemm_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    group_size,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    tile_idx = tle.program_id(0)
    total_grid = tle.num_programs(0)
    last_problem_end = tile_idx * 0
    group_start = (tile_idx * 0).to(tl.int64)
    a_descriptor = tl.make_tensor_descriptor(
        group_A,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_M, BLOCK_K],
    )
    for group_idx in range(group_size):
        group_end = tl.load(group_list + group_idx).to(tl.int64)
        group_m = group_end - group_start

        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles

        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(
                    tile_idx_in_gemm,
                    group_m,
                    N,
                    BLOCK_M,
                    BLOCK_N,
                    GROUP_M,
                )

                row_start = group_start + tile_m_idx * BLOCK_M
                local_m = tile_m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_m = group_start + local_m
                offs_n = tile_n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)
                mask_m = local_m < group_m
                mask_n = offs_n < N

                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, tl.cdiv(K, BLOCK_K)):
                    k_offsets = k * BLOCK_K + offs_k
                    mask_k = k_offsets < K
                    b_ptrs = (
                        group_B
                        + group_idx * K * N
                        + k_offsets[:, None] * N
                        + offs_n[None, :]
                    )
                    if K % BLOCK_K == 0:
                        a = tl.load_tensor_descriptor(
                            a_descriptor,
                            [row_start.to(tl.int32), k * BLOCK_K],
                        )
                    else:
                        a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                        a = tl.load(
                            a_ptrs,
                            mask=mask_m[:, None] & mask_k[None, :],
                            other=0.0,
                        )
                    b = tl.load(
                        b_ptrs,
                        mask=mask_k[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)

                out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                tl.store(
                    out_ptrs,
                    accumulator.to(tl.float16),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                tile_idx += total_grid

        last_problem_end = current_problem_end
        group_start = group_end


@libentry()
@libtuner(configs=runtime.get_tuned_config("group_tf32gemm"), key=["M", "N", "K"])
@triton.jit
def grouped_tf32gemm_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    group_size,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    tile_idx = tle.program_id(0)
    total_grid = tle.num_programs(0)
    last_problem_end = tile_idx * 0
    group_start = (tile_idx * 0).to(tl.int64)
    a_descriptor = tl.make_tensor_descriptor(
        group_A,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_M, BLOCK_K],
    )
    for group_idx in range(group_size):
        group_end = tl.load(group_list + group_idx).to(tl.int64)
        group_m = group_end - group_start

        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles

        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(
                    tile_idx_in_gemm,
                    group_m,
                    N,
                    BLOCK_M,
                    BLOCK_N,
                    GROUP_M,
                )

                row_start = group_start + tile_m_idx * BLOCK_M
                local_m = tile_m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_m = group_start + local_m
                offs_n = tile_n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)
                mask_m = local_m < group_m
                mask_n = offs_n < N

                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, tl.cdiv(K, BLOCK_K)):
                    k_offsets = k * BLOCK_K + offs_k
                    mask_k = k_offsets < K
                    b_ptrs = (
                        group_B
                        + group_idx * K * N
                        + k_offsets[:, None] * N
                        + offs_n[None, :]
                    )
                    if K % BLOCK_K == 0:
                        a = tl.load_tensor_descriptor(
                            a_descriptor,
                            [row_start.to(tl.int32), k * BLOCK_K],
                        )
                    else:
                        a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                        a = tl.load(
                            a_ptrs,
                            mask=mask_m[:, None] & mask_k[None, :],
                            other=0.0,
                        )
                    b = tl.load(
                        b_ptrs,
                        mask=mask_k[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    accumulator = tl.dot(
                        a,
                        b,
                        accumulator,
                        out_dtype=tl.float32,
                        input_precision="hf32",
                    )

                out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                tl.store(
                    out_ptrs,
                    accumulator,
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                tile_idx += total_grid

        last_problem_end = current_problem_end
        group_start = group_end


@libentry()
@triton.jit
def grouped_bfgemm_n_chunk_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    group_size,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    core_idx = tle.program_id(0)
    total_grid = tle.num_programs(0)
    task_idx = core_idx
    last_problem_end = core_idx * 0
    group_start = (core_idx * 0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    a_descriptor = tl.make_tensor_descriptor(
        group_A,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_M, BLOCK_K],
    )
    for group_idx in range(group_size):
        group_end = tl.load(group_list + group_idx)
        group_m = group_end - group_start
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        for n_chunk_start in range(0, N, 2048):
            chunk_n = min(2048, N - n_chunk_start)
            num_n_tiles = tl.cdiv(chunk_n, BLOCK_N)
            current_problem_end = last_problem_end + num_m_tiles * num_n_tiles
            if task_idx >= last_problem_end and task_idx < current_problem_end:
                loop_count = (
                    current_problem_end - task_idx + total_grid - 1
                ) // total_grid
                for _ in tl.range(loop_count):
                    task_idx_in_chunk = task_idx - last_problem_end
                    m_tile = task_idx_in_chunk // num_n_tiles
                    n_tile = task_idx_in_chunk % num_n_tiles
                    row_start = group_start + m_tile * BLOCK_M
                    local_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_m = group_start + local_m
                    offs_n = n_chunk_start + n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
                    mask_m = local_m < group_m

                    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    for k in range(0, tl.cdiv(K, BLOCK_K)):
                        k_offsets = k * BLOCK_K + offs_k
                        b_ptrs = (
                            group_B
                            + group_idx * K * N
                            + k_offsets[:, None] * N
                            + offs_n[None, :]
                        )
                        a = tl.load_tensor_descriptor(
                            a_descriptor,
                            [row_start.to(tl.int32), k * BLOCK_K],
                        )
                        b = tl.load(b_ptrs)
                        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)

                    out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                    tl.store(
                        out_ptrs,
                        accumulator.to(tl.bfloat16),
                        mask=mask_m[:, None],
                    )
                    task_idx += total_grid
            last_problem_end = current_problem_end
        group_start = group_end


def group_bfgemm(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    group_size, _, N = group_B.shape

    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2
    if K == 2048 and N == 7168:
        grouped_bfgemm_n_chunk_kernel[(num_aicores,)](
            M,
            N,
            K,
            group_A,
            group_B,
            group_list,
            group_out,
            group_size,
            BLOCK_M=128,
            BLOCK_N=256,
            BLOCK_K=256,
            num_stages=2,
            num_warps=8,
            unit_flag=True,
            sync_solver=False,
        )
        return group_out

    grouped_bfgemm_kernel[(num_aicores,)](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        group_size,
        sync_solver=False,
    )
    return group_out


def group_hgemm(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    group_size, _, N = group_B.shape
    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2

    grouped_hgemm_kernel[(num_aicores,)](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        group_size,
        sync_solver=False,
    )
    return group_out


def group_tf32gemm(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    group_size, _, N = group_B.shape
    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2

    grouped_tf32gemm_kernel[(num_aicores,)](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        group_size,
        sync_solver=False,
    )
    return group_out


@libentry()
@libtuner(configs=runtime.get_tuned_config("group_i8gemm"), key=["M", "N", "K"])
@triton.jit
def grouped_i8gemm_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    i_scales,
    w_scales,
    group_size,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    stride_is: tl.constexpr,
    stride_we: tl.constexpr,
    stride_wn: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DEQUANT: tl.constexpr,
):
    tile_idx = tle.program_id(0)
    total_grid = tle.num_programs(0)
    last_problem_end = tile_idx * 0
    group_start = (tile_idx * 0).to(tl.int64)

    for group_idx in range(group_size):
        group_end = tl.load(group_list + group_idx).to(tl.int64)
        group_m = group_end - group_start

        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles

        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(
                    tile_idx_in_gemm,
                    group_m,
                    N,
                    BLOCK_M,
                    BLOCK_N,
                    GROUP_M,
                )

                local_m = tile_m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_m = group_start + local_m
                offs_n = tile_n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)
                mask_m = local_m < group_m
                mask_n = offs_n < N

                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
                b_base = group_B + group_idx.to(tl.int64) * stride_be
                for k in range(0, tl.cdiv(K, BLOCK_K)):
                    k_offsets = k * BLOCK_K + offs_k
                    mask_k = k_offsets < K
                    a_ptrs = (
                        group_A
                        + offs_m[:, None] * stride_am
                        + k_offsets[None, :] * stride_ak
                    )
                    b_ptrs = (
                        b_base
                        + k_offsets[:, None] * stride_bk
                        + offs_n[None, :] * stride_bn
                    )
                    a = tl.load(
                        a_ptrs,
                        mask=mask_m[:, None] & mask_k[None, :],
                        other=0,
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=mask_k[:, None] & mask_n[None, :],
                        other=0,
                    )
                    accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)

                out_ptrs = (
                    group_out
                    + offs_m[:, None] * stride_om
                    + offs_n[None, :] * stride_on
                )
                out_mask = mask_m[:, None] & mask_n[None, :]
                if DEQUANT:
                    i_scale = tl.load(
                        i_scales + offs_m * stride_is,
                        mask=mask_m,
                        other=0.0,
                    )
                    w_scale = tl.load(
                        w_scales + group_idx.to(tl.int64) * stride_we + offs_n * stride_wn,
                        mask=mask_n,
                        other=0.0,
                    )
                    result = (
                        accumulator.to(tl.float32) * i_scale[:, None] * w_scale[None, :]
                    ).to(group_out.dtype.element_ty)
                else:
                    result = accumulator
                tl.store(out_ptrs, result, mask=out_mask)
                tile_idx += total_grid

        last_problem_end = current_problem_end
        group_start = group_end


def group_i8gemm(
    group_A,
    group_B,
    group_list,
    group_out,
    i_scales=None,
    w_scales=None,
    use_recast=None,
):
    assert group_A.ndim == 2 and group_B.ndim == 3 and group_list.ndim == 1
    assert group_A.dtype == torch.int8 and group_B.dtype == torch.int8
    M, K = group_A.shape
    group_size, BK, N = group_B.shape
    assert BK == K
    assert group_list.numel() == group_size
    assert group_out.shape == (M, N)
    if group_out.dtype == torch.int32:
        dequant = False
        assert i_scales is None and w_scales is None
    else:
        assert group_out.dtype.is_floating_point
        dequant = True
        assert i_scales is not None and w_scales is not None
        assert i_scales.shape == (M,) and w_scales.shape == (group_size, N)
    if use_recast:
        raise NotImplementedError(
            "bf16-recast dot is not supported on the Ascend backend"
        )
    if group_size == 0 or M == 0 or N == 0:
        return group_out
    if i_scales is None:
        i_scales = group_list
        w_scales = group_list
        stride_is, stride_we, stride_wn = 1, 1, 1
    else:
        stride_is = i_scales.stride(0)
        stride_we, stride_wn = w_scales.stride()

    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2

    grouped_i8gemm_kernel[(num_aicores,)](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        i_scales,
        w_scales,
        group_size,
        group_A.stride(0),
        group_A.stride(1),
        group_B.stride(0),
        group_B.stride(1),
        group_B.stride(2),
        group_out.stride(0),
        group_out.stride(1),
        stride_is,
        stride_we,
        stride_wn,
        DEQUANT=dequant,
        sync_solver=False,
    )
    return group_out
