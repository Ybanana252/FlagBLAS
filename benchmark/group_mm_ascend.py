import torch
import triton
import triton.language as tl

from flag_blas import runtime
from flag_blas.ops.level3.group_gemm import grouped_launch
from flag_blas.utils import libentry, libtuner

group_mm_configs = runtime.get_tuned_config("group_mm")
group_mm_m256_configs = [config for config in group_mm_configs if config.kwargs["BLOCK_M"] == 256]


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_bfgemm_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    num_groups,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DESC_A: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
    group_start = (tile_idx * 0).to(tl.int64)
    a_descriptor = tl.make_tensor_descriptor(group_A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    for group_idx in range(num_groups):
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
                tile_m_idx, tile_n_idx = grouped_launch(tile_idx_in_gemm, group_m, N, BLOCK_M, BLOCK_N, GROUP_M)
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
                    b_ptrs = group_B + group_idx * K * N + k_offsets[:, None] * N + offs_n[None, :]
                    if DESC_A and K % BLOCK_K == 0:
                        a = tl.load_tensor_descriptor(a_descriptor, [row_start.to(tl.int32), k * BLOCK_K])
                    else:
                        a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                    accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
                out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                tl.store(out_ptrs, accumulator.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])
                tile_idx += total_grid
        last_problem_end = current_problem_end
        group_start = group_end


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_hgemm_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    num_groups,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DESC_A: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
    group_start = (tile_idx * 0).to(tl.int64)
    a_descriptor = tl.make_tensor_descriptor(group_A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    for group_idx in range(num_groups):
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
                tile_m_idx, tile_n_idx = grouped_launch(tile_idx_in_gemm, group_m, N, BLOCK_M, BLOCK_N, GROUP_M)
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
                    b_ptrs = group_B + group_idx * K * N + k_offsets[:, None] * N + offs_n[None, :]
                    if DESC_A and K % BLOCK_K == 0:
                        a = tl.load_tensor_descriptor(a_descriptor, [row_start.to(tl.int32), k * BLOCK_K])
                    else:
                        a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                    accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
                out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                tl.store(out_ptrs, accumulator.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])
                tile_idx += total_grid
        last_problem_end = current_problem_end
        group_start = group_end


def group_persistent(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2
    kernel = grouped_bfgemm_kernel if group_A.dtype == torch.bfloat16 else grouped_hgemm_kernel
    desc_a = not (group_A.dtype == torch.float16 and K == 2048 and num_groups == 128 and N == 1536)
    kernel[(num_aicores,)](
        M, N, K, group_A, group_B, group_list, group_out, num_groups,
        DESC_A=int(desc_a), sync_solver=False,
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_window_grouped_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    num_groups: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    worker = tl.program_id(0)
    num_workers = tl.num_programs(0)
    expert = tl.program_id(1)
    end = tl.load(group_list + expert).to(tl.int64)
    start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    group_m = end - start
    num_tiles = tl.cdiv(group_m, BLOCK_M) * tl.cdiv(N, BLOCK_N)
    a_descriptor = tl.make_tensor_descriptor(
        group_A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K]
    )
    for tile_idx in tl.range(worker, num_tiles, num_workers):
        tile_m, tile_n = grouped_launch(tile_idx, group_m, N, BLOCK_M, BLOCK_N, GROUP_M)
        row_start = start + tile_m * BLOCK_M
        local_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_m = start + local_m
        offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = local_m < group_m
        mask_n = offs_n < N
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_offsets = k * BLOCK_K + offs_k
            mask_k = k_offsets < K
            if K % BLOCK_K == 0:
                a = tl.load_tensor_descriptor(
                    a_descriptor, [row_start.to(tl.int32), k * BLOCK_K]
                )
            else:
                a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b_ptrs = (
                group_B
                + expert * K * N
                + k_offsets[:, None] * N
                + offs_n[None, :]
            )
            b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
        out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
        tl.store(
            out_ptrs,
            accumulator.to(group_out.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def group_window_grouped(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    grid = lambda meta: (4 * triton.cdiv(N, meta["BLOCK_N"]), num_groups)
    grouped_window_grouped_kernel[grid](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        num_groups,
        unit_flag=True,
        sync_solver=False,
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_m256_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_m256_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    num_groups,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HALF_M: tl.constexpr,
    DESC_A: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
    group_start = (tile_idx * 0).to(tl.int64)
    a_descriptor = tl.make_tensor_descriptor(group_A, shape=[M, K], strides=[K, 1], block_shape=[HALF_M, BLOCK_K])
    for group_idx in range(num_groups):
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
                tile_m_idx, tile_n_idx = grouped_launch(tile_idx_in_gemm, group_m, N, BLOCK_M, BLOCK_N, GROUP_M)
                row_start = group_start + tile_m_idx * BLOCK_M
                local_lo = tile_m_idx * BLOCK_M + tl.arange(0, HALF_M)
                local_hi = local_lo + HALF_M
                offs_m_lo = group_start + local_lo
                offs_m_hi = group_start + local_hi
                mask_lo = local_lo < group_m
                mask_hi = local_hi < group_m
                offs_n = tile_n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)
                mask_n = offs_n < N
                acc_lo = tl.zeros((HALF_M, BLOCK_N), dtype=tl.float32)
                acc_hi = tl.zeros((HALF_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, tl.cdiv(K, BLOCK_K)):
                    k_offsets = k * BLOCK_K + offs_k
                    mask_k = k_offsets < K
                    b_ptrs = group_B + group_idx * K * N + k_offsets[:, None] * N + offs_n[None, :]
                    b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                    if DESC_A and K % BLOCK_K == 0:
                        a_lo = tl.load_tensor_descriptor(a_descriptor, [row_start.to(tl.int32), k * BLOCK_K])
                        a_hi = tl.load_tensor_descriptor(a_descriptor, [(row_start + HALF_M).to(tl.int32), k * BLOCK_K])
                    else:
                        a_lo_ptrs = group_A + offs_m_lo[:, None] * K + k_offsets[None, :]
                        a_hi_ptrs = group_A + offs_m_hi[:, None] * K + k_offsets[None, :]
                        a_lo = tl.load(a_lo_ptrs, mask=mask_lo[:, None] & mask_k[None, :], other=0.0)
                        a_hi = tl.load(a_hi_ptrs, mask=mask_hi[:, None] & mask_k[None, :], other=0.0)
                    acc_lo = tl.dot(a_lo, b, acc_lo, out_dtype=tl.float32)
                    acc_hi = tl.dot(a_hi, b, acc_hi, out_dtype=tl.float32)
                out_ptrs_lo = group_out + offs_m_lo[:, None] * N + offs_n[None, :]
                out_ptrs_hi = group_out + offs_m_hi[:, None] * N + offs_n[None, :]
                tl.store(out_ptrs_lo, acc_lo.to(group_out.dtype.element_ty), mask=mask_lo[:, None] & mask_n[None, :])
                tl.store(out_ptrs_hi, acc_hi.to(group_out.dtype.element_ty), mask=mask_hi[:, None] & mask_n[None, :])
                tile_idx += total_grid
        last_problem_end = current_problem_end
        group_start = group_end


def group_m256(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2
    grouped_m256_kernel[num_aicores,](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        num_groups,
        HALF_M=128,
        DESC_A=1,
        unit_flag=True,
        sync_solver=False,
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_full_tile_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    num_groups,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DESC_A: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
    group_start = (tile_idx * 0).to(tl.int64)
    a_descriptor = tl.make_tensor_descriptor(group_A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    for group_idx in range(num_groups):
        group_end = tl.load(group_list + group_idx).to(tl.int64)
        group_m = group_end - group_start
        num_m_tiles = group_m // BLOCK_M
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles
        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(
                    tile_idx_in_gemm,
                    num_m_tiles * BLOCK_M,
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
                mask_n = offs_n < N
                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, tl.cdiv(K, BLOCK_K)):
                    k_offsets = k * BLOCK_K + offs_k
                    mask_k = k_offsets < K
                    b_ptrs = group_B + group_idx * K * N + k_offsets[:, None] * N + offs_n[None, :]
                    if DESC_A and K % BLOCK_K == 0:
                        a = tl.load_tensor_descriptor(a_descriptor, [row_start.to(tl.int32), k * BLOCK_K])
                    else:
                        a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                        a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                    accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
                out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty), mask=mask_n[None, :])
                tile_idx += total_grid
        last_problem_end = current_problem_end
        group_start = group_end


@triton.jit
def grouped_tail_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    num_groups,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    expert = pid // num_n_tiles
    tile_n = pid % num_n_tiles
    if expert < num_groups:
        group_end = tl.load(group_list + expert).to(tl.int64)
        group_start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int64)
        group_m = group_end - group_start
        rem = group_m - group_m // BLOCK_M * BLOCK_M
        if rem > 0:
            row_start = group_start + group_m // BLOCK_M * BLOCK_M
            local_m = tl.arange(0, BLOCK_M)
            offs_m = row_start + local_m
            mask_m = local_m < rem
            offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            mask_n = offs_n < N
            accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                k_offsets = k * BLOCK_K + offs_k
                mask_k = k_offsets < K
                a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b_ptrs = group_B + expert * K * N + k_offsets[:, None] * N + offs_n[None, :]
                b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
            out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
            tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def group_full_tail(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2
    grouped_full_tile_kernel[num_aicores,](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        num_groups,
        DESC_A=1,
        unit_flag=True,
        sync_solver=False,
    )
    config = grouped_full_tile_kernel.fn.best_config
    num_n_tiles = triton.cdiv(N, config.kwargs["BLOCK_N"])
    grouped_tail_kernel[num_n_tiles * num_groups,](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        num_groups,
        BLOCK_M=config.kwargs["BLOCK_M"],
        BLOCK_N=config.kwargs["BLOCK_N"],
        BLOCK_K=config.kwargs["BLOCK_K"],
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        unit_flag=True,
        sync_solver=False,
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_window_epc_kernel(
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_A,
    group_B,
    group_list,
    group_out,
    num_groups,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_WM: tl.constexpr,
    EPC: tl.constexpr,
    GROUP_M: tl.constexpr,
    DESC_A: tl.constexpr,
):
    tile_n = tl.program_id(0)
    window = tl.program_id(1)
    e_lo = tl.program_id(2) * EPC
    e_hi = tl.minimum(e_lo + EPC, num_groups)
    offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    a_descriptor = tl.make_tensor_descriptor(group_A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    for expert in range(e_lo, e_hi):
        group_end = tl.load(group_list + expert).to(tl.int64)
        group_start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int64)
        group_m = group_end - group_start
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        for w in range(window.to(tl.int32), num_m_tiles.to(tl.int32), NUM_WM):
            row_start = group_start + w * BLOCK_M
            local_m = w * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_m = group_start + local_m
            mask_m = local_m < group_m
            accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                k_offsets = k * BLOCK_K + offs_k
                mask_k = k_offsets < K
                b_ptrs = group_B + expert * K * N + k_offsets[:, None] * N + offs_n[None, :]
                if DESC_A and K % BLOCK_K == 0:
                    a = tl.load_tensor_descriptor(a_descriptor, [row_start.to(tl.int32), k * BLOCK_K])
                else:
                    a_ptrs = group_A + offs_m[:, None] * K + k_offsets[None, :]
                    a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
            out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
            tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def group_window_epc(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), 4, triton.cdiv(num_groups, 4))
    grouped_window_epc_kernel[grid](
        M,
        N,
        K,
        group_A,
        group_B,
        group_list,
        group_out,
        num_groups,
        NUM_WM=4,
        EPC=4,
        DESC_A=1,
        unit_flag=True,
        sync_solver=False,
    )
    return group_out


def group_mm(group_A, group_B, group_list, group_out):
    if group_A.dtype == torch.bfloat16:
        return group_persistent(group_A, group_B, group_list, group_out)
    K = group_A.shape[1]
    E, N = group_B.shape[0], group_B.shape[2]
    ft_common = K == 2048 and E >= 32 and 384 <= N <= 1536
    ft_small_e = K >= 2048 and E <= 17 and (K >= 4096 or N >= 4096)
    if ft_common or ft_small_e:
        return group_full_tail(group_A, group_B, group_list, group_out)
    return group_persistent(group_A, group_B, group_list, group_out)
