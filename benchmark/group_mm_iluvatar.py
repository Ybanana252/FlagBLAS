import torch
import triton
import triton.language as tl

import flag_blas
from flag_blas import runtime
from flag_blas.ops.level3.group_gemm import grouped_launch
from flag_blas.utils import libentry, libtuner

group_mm_configs = runtime.get_tuned_config("group_mm")
group_mm_m256_configs = [config for config in group_mm_configs if config.kwargs["BLOCK_M"] == 256]


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_persistent_kernel(
    group_A,
    group_B,
    group_list,
    group_out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    num_groups: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    total_grid = tl.num_programs(axis=0)
    tile_idx = tl.program_id(axis=0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    last_problem_end = 0
    group_start = 0
    group_end = 0
    offs_n0 = tl.arange(0, BLOCK_N)
    for group_idx in range(num_groups):
        group_end = tl.load(group_list + group_idx).to(tl.int32)
        m = group_end - group_start
        num_m_tiles = tl.cdiv(m, BLOCK_M)
        num_tiles = num_m_tiles * num_n_tiles
        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(tile_idx_in_gemm, m, N, BLOCK_M, BLOCK_N, GROUP_M)
                offs = group_start + tile_m_idx * BLOCK_M
                offs_m = offs + tl.arange(0, BLOCK_M)
                ld_rows = tl.minimum(tl.arange(0, BLOCK_M), group_end - 1 - offs)
                offs_n = tile_n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)
                a_base = group_A + offs.to(tl.int64) * stride_am
                b_base = group_B + group_idx.to(tl.int64) * stride_be + (tile_n_idx * BLOCK_N).to(tl.int64) * stride_bn
                a_ptrs = a_base + ld_rows[:, None] * stride_am + offs_k[None, :] * stride_ak
                b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n0[None, :] * stride_bn
                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                num_k = tl.cdiv(K, BLOCK_K)
                if N % BLOCK_N == 0 and K % BLOCK_K == 0:
                    for k in tl.range(0, num_k, num_stages=PIPE_STAGES, loop_unroll_factor=1):
                        a = tl.load(a_ptrs)
                        b = tl.load(b_ptrs)
                        accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                        a_ptrs += BLOCK_K * stride_ak
                        b_ptrs += BLOCK_K * stride_bk
                else:
                    for k in tl.range(0, num_k, num_stages=PIPE_STAGES, loop_unroll_factor=1):
                        a = tl.load(a_ptrs, mask=offs_k[None, :] + k * BLOCK_K < K, other=0)
                        b = tl.load(b_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] + k * BLOCK_K < K), other=0)
                        accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                        a_ptrs += BLOCK_K * stride_ak
                        b_ptrs += BLOCK_K * stride_bk
                out_rows = offs_m.to(tl.int64)
                row_mask = out_rows[:, None] < group_end.to(tl.int64)
                n_mask = offs_n[None, :] < N
                out_ptrs = group_out + out_rows[:, None] * stride_om + offs_n[None, :] * stride_on
                tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty), mask=row_mask & n_mask)
                tile_idx += total_grid
        last_problem_end = current_problem_end
        group_start = group_end


def _num_cus():
    try:
        return torch.cuda.get_device_properties('cuda').multi_processor_count
    except Exception:
        return 64


def group_persistent(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    grouped_persistent_kernel[(2 * _num_cus(),)](
        group_A, group_B, group_list, group_out, M, N, K, num_groups,
        *group_A.stride(), *group_B.stride(), *group_out.stride(),
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_window_grouped_kernel(
    group_A,
    group_B,
    group_list,
    group_out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    num_groups: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    worker = tl.program_id(0)
    num_workers = tl.num_programs(0)
    expert = tl.program_id(1)
    end = tl.load(group_list + expert).to(tl.int32)
    start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int32)
    group_m = end - start
    num_tiles = tl.cdiv(group_m, BLOCK_M) * tl.cdiv(N, BLOCK_N)
    offs_n0 = tl.arange(0, BLOCK_N)
    for tile_idx in tl.range(worker, num_tiles, num_workers, loop_unroll_factor=1):
        tile_m, tile_n = grouped_launch(tile_idx, group_m, N, BLOCK_M, BLOCK_N, GROUP_M)
        offs = start + tile_m * BLOCK_M
        offs_m = offs + tl.arange(0, BLOCK_M)
        offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        ld_rows = tl.minimum(tl.arange(0, BLOCK_M), end - 1 - offs)
        a_ptrs = (
            group_A
            + offs.to(tl.int64) * stride_am
            + ld_rows[:, None] * stride_am
            + offs_k[None, :] * stride_ak
        )
        b_base = group_B + expert.to(tl.int64) * stride_be + (tile_n * BLOCK_N).to(tl.int64) * stride_bn
        b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n0[None, :] * stride_bn
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in tl.range(
            0, tl.cdiv(K, BLOCK_K), num_stages=PIPE_STAGES, loop_unroll_factor=1
        ):
            k_mask = offs_k + k * BLOCK_K < K
            a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
            b = tl.load(
                b_ptrs,
                mask=(offs_n[None, :] < N) & k_mask[:, None],
                other=0,
            )
            accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        out_rows = offs_m.to(tl.int64)
        out_ptrs = group_out + out_rows[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(
            out_ptrs,
            accumulator.to(group_out.dtype.element_ty),
            mask=(out_rows[:, None] < end.to(tl.int64)) & (offs_n[None, :] < N),
        )


def group_window_grouped(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    grid = lambda meta: (16 * triton.cdiv(N, meta["BLOCK_N"]), num_groups)
    grouped_window_grouped_kernel[grid](
        group_A,
        group_B,
        group_list,
        group_out,
        M,
        N,
        K,
        num_groups,
        *group_A.stride(),
        *group_B.stride(),
        *group_out.stride(),
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_m256_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_m256_kernel(
    group_A,
    group_B,
    group_list,
    group_out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    num_groups: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    NUM_WM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HALF_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    tile_n = tl.program_id(0)
    window = tl.program_id(1)
    expert = tl.program_id(2)
    end = tl.load(group_list + expert).to(tl.int32)
    start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int32)
    num_tiles = tl.cdiv(end - start, BLOCK_M)
    offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    rows = tl.arange(0, HALF_M)
    b_base = group_B + expert.to(tl.int64) * stride_be
    for w in tl.range(window, num_tiles, NUM_WM, num_stages=1):
        offs = start + w * BLOCK_M
        offs_m_lo = offs + rows
        offs_m_hi = offs + HALF_M + rows
        ld_lo = tl.minimum(rows, end - 1 - offs)
        ld_hi = tl.minimum(rows + HALF_M, end - 1 - offs)
        a_base = group_A + offs.to(tl.int64) * stride_am
        a_lo_ptrs = a_base + ld_lo[:, None] * stride_am + offs_k[None, :] * stride_ak
        a_hi_ptrs = a_base + ld_hi[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc_lo = tl.zeros((HALF_M, BLOCK_N), dtype=tl.float32)
        acc_hi = tl.zeros((HALF_M, BLOCK_N), dtype=tl.float32)
        if N % BLOCK_N == 0 and K % BLOCK_K == 0:
            for k in tl.range(0, K // BLOCK_K, num_stages=PIPE_STAGES, loop_unroll_factor=1):
                a_lo = tl.load(a_lo_ptrs)
                a_hi = tl.load(a_hi_ptrs)
                b = tl.load(b_ptrs)
                acc_lo = tl.dot(a_lo, b, acc=acc_lo, out_dtype=tl.float32)
                acc_hi = tl.dot(a_hi, b, acc=acc_hi, out_dtype=tl.float32)
                a_lo_ptrs += BLOCK_K * stride_ak
                a_hi_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        else:
            for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=PIPE_STAGES, loop_unroll_factor=1):
                k_mask = offs_k + k * BLOCK_K < K
                a_lo = tl.load(a_lo_ptrs, mask=k_mask[None, :], other=0)
                a_hi = tl.load(a_hi_ptrs, mask=k_mask[None, :], other=0)
                b = tl.load(b_ptrs, mask=(offs_n[None, :] < N) & k_mask[:, None], other=0)
                acc_lo = tl.dot(a_lo, b, acc=acc_lo, out_dtype=tl.float32)
                acc_hi = tl.dot(a_hi, b, acc=acc_hi, out_dtype=tl.float32)
                a_lo_ptrs += BLOCK_K * stride_ak
                a_hi_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        n_mask = offs_n[None, :] < N
        out_lo = offs_m_lo.to(tl.int64)
        out_hi = offs_m_hi.to(tl.int64)
        out_ptrs_lo = group_out + out_lo[:, None] * stride_om + offs_n[None, :] * stride_on
        out_ptrs_hi = group_out + out_hi[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs_lo, acc_lo.to(group_out.dtype.element_ty), mask=(out_lo[:, None] < end.to(tl.int64)) & n_mask)
        tl.store(out_ptrs_hi, acc_hi.to(group_out.dtype.element_ty), mask=(out_hi[:, None] < end.to(tl.int64)) & n_mask)


def group_m256(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), 4, num_groups)
    grouped_m256_kernel[grid](
        group_A,
        group_B,
        group_list,
        group_out,
        M,
        N,
        K,
        num_groups,
        *group_A.stride(),
        *group_B.stride(),
        *group_out.stride(),
        NUM_WM=4,
        HALF_M=128,
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_full_tile_kernel(
    group_A,
    group_B,
    group_list,
    group_out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    num_groups: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    NUM_WM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    tile_n = tl.program_id(0)
    window = tl.program_id(1)
    expert = tl.program_id(2)
    end = tl.load(group_list + expert).to(tl.int32)
    start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int32)
    num_full = (end - start) // BLOCK_M
    offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    b_base = group_B + expert.to(tl.int64) * stride_be
    for w in tl.range(window, num_full, NUM_WM, num_stages=1):
        offs = start + w * BLOCK_M
        offs_m = offs + tl.arange(0, BLOCK_M)
        a_base = group_A + offs.to(tl.int64) * stride_am
        a_ptrs = a_base + tl.arange(0, BLOCK_M)[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if N % BLOCK_N == 0 and K % BLOCK_K == 0:
            for k in tl.range(0, K // BLOCK_K, num_stages=PIPE_STAGES, loop_unroll_factor=1):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        else:
            for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=PIPE_STAGES, loop_unroll_factor=1):
                a = tl.load(a_ptrs, mask=offs_k[None, :] + k * BLOCK_K < K, other=0)
                b = tl.load(b_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] + k * BLOCK_K < K), other=0)
                accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        out_rows = offs_m.to(tl.int64)
        out_ptrs = group_out + out_rows[:, None] * stride_om + offs_n[None, :] * stride_on
        if N % BLOCK_N == 0:
            tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty))
        else:
            tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty), mask=offs_n[None, :] < N)


@triton.jit
def grouped_tail_kernel(
    group_A,
    group_B,
    group_list,
    group_out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    num_groups: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    tile_n = tl.program_id(0)
    expert = tl.program_id(1)
    end = tl.load(group_list + expert).to(tl.int32)
    start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int32)
    rem = end - start - (end - start) // BLOCK_M * BLOCK_M
    if rem > 0:
        offs = start + (end - start) // BLOCK_M * BLOCK_M
        offs_m = offs + tl.arange(0, BLOCK_M)
        row_mask = offs_m < end
        ld_rows = tl.minimum(tl.arange(0, BLOCK_M), end - 1 - offs)
        offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        b_base = group_B + expert.to(tl.int64) * stride_be
        a_base = group_A + offs.to(tl.int64) * stride_am
        a_ptrs = a_base + ld_rows[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if N % BLOCK_N == 0 and K % BLOCK_K == 0:
            for k in tl.range(0, K // BLOCK_K, num_stages=PIPE_STAGES, loop_unroll_factor=1):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        else:
            for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=PIPE_STAGES, loop_unroll_factor=1):
                a = tl.load(a_ptrs, mask=offs_k[None, :] + k * BLOCK_K < K, other=0)
                b = tl.load(b_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] + k * BLOCK_K < K), other=0)
                accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        out_rows = offs_m.to(tl.int64)
        out_ptrs = group_out + out_rows[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = row_mask[:, None] & (offs_n[None, :] < N)
        tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty), mask=out_mask)


def group_full_tail(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), 16, num_groups)
    grouped_full_tile_kernel[grid](
        group_A,
        group_B,
        group_list,
        group_out,
        M,
        N,
        K,
        num_groups,
        *group_A.stride(),
        *group_B.stride(),
        *group_out.stride(),
        NUM_WM=16,
    )
    config = grouped_full_tile_kernel.fn.best_config
    grouped_tail_kernel[triton.cdiv(N, config.kwargs["BLOCK_N"]), num_groups](
        group_A,
        group_B,
        group_list,
        group_out,
        M,
        N,
        K,
        num_groups,
        *group_A.stride(),
        *group_B.stride(),
        *group_out.stride(),
        BLOCK_M=config.kwargs["BLOCK_M"],
        BLOCK_N=config.kwargs["BLOCK_N"],
        BLOCK_K=config.kwargs["BLOCK_K"],
        PIPE_STAGES=config.kwargs["PIPE_STAGES"],
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return group_out


@libentry()
@libtuner(configs=group_mm_configs, key=["M", "N", "K", "num_groups"])
@triton.jit
def grouped_window_epc_kernel(
    group_A,
    group_B,
    group_list,
    group_out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    num_groups: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    NUM_WM: tl.constexpr,
    EPC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    tile_n = tl.program_id(0)
    window = tl.program_id(1)
    e_lo = tl.program_id(2) * EPC
    e_hi = tl.minimum(e_lo + EPC, num_groups)
    offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    for expert in range(e_lo, e_hi):
        end = tl.load(group_list + expert).to(tl.int32)
        start = tl.load(group_list + expert - 1, mask=expert > 0, other=0).to(tl.int32)
        num_tiles = tl.cdiv(end - start, BLOCK_M)
        b_base = group_B + expert.to(tl.int64) * stride_be
        for w in tl.range(window, num_tiles, NUM_WM, num_stages=1):
            offs = start + w * BLOCK_M
            offs_m = offs + tl.arange(0, BLOCK_M)
            ld_rows = tl.minimum(tl.arange(0, BLOCK_M), end - 1 - offs)
            a_base = group_A + offs.to(tl.int64) * stride_am
            a_ptrs = a_base + ld_rows[:, None] * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            if N % BLOCK_N == 0 and K % BLOCK_K == 0:
                for k in tl.range(0, K // BLOCK_K, num_stages=PIPE_STAGES, loop_unroll_factor=1):
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                    accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                    a_ptrs += BLOCK_K * stride_ak
                    b_ptrs += BLOCK_K * stride_bk
            else:
                for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=PIPE_STAGES, loop_unroll_factor=1):
                    a = tl.load(a_ptrs, mask=offs_k[None, :] + k * BLOCK_K < K, other=0)
                    b = tl.load(b_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] + k * BLOCK_K < K), other=0)
                    accumulator = tl.dot(a, b, acc=accumulator, out_dtype=tl.float32)
                    a_ptrs += BLOCK_K * stride_ak
                    b_ptrs += BLOCK_K * stride_bk
            out_rows = offs_m.to(tl.int64)
            out_mask = (out_rows[:, None] < end.to(tl.int64)) & (offs_n[None, :] < N)
            out_ptrs = group_out + out_rows[:, None] * stride_om + offs_n[None, :] * stride_on
            tl.store(out_ptrs, accumulator.to(group_out.dtype.element_ty), mask=out_mask)


def group_window_epc(group_A, group_B, group_list, group_out):
    M, K = group_A.shape
    num_groups, _, N = group_B.shape
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), 4, triton.cdiv(num_groups, 4))
    grouped_window_epc_kernel[grid](
        group_A,
        group_B,
        group_list,
        group_out,
        M,
        N,
        K,
        num_groups,
        *group_A.stride(),
        *group_B.stride(),
        *group_out.stride(),
        NUM_WM=4,
        EPC=4,
    )
    return group_out


def group_mm(group_A, group_B, group_list, group_out):
    K = group_A.shape[1]
    N = group_B.shape[2]
    if 128 < K <= 768 and N >= 2048:
        return group_m256(group_A, group_B, group_list, group_out)
    if 128 < K <= 512:
        return group_window_epc(group_A, group_B, group_list, group_out)
    if group_A.dtype == torch.bfloat16:
        return flag_blas.group_bfgemm(group_A, group_B, group_list, group_out)
    return flag_blas.group_hgemm(group_A, group_B, group_list, group_out)
