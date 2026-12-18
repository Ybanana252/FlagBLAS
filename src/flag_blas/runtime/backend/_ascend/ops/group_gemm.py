import torch
import triton
import triton.language as tl

from flag_blas import runtime
from flag_blas.ops.level3.group_gemm import grouped_launch
from flag_blas.utils import libentry, libtuner


def with_desc_configs(configs):
    return [
        triton.Config(
            {**config.kwargs, "DESC_A": desc_a},
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            num_ctas=config.num_ctas,
            pre_hook=config.pre_hook,
        )
        for config in configs
        for desc_a in (0, 1)
    ]


def _prune_desc_configs(configs, named_args, **kwargs):
    desc_a = not (
        named_args["group_A"].dtype == torch.float16
        and named_args["K"] == 2048
        and named_args["group_size"] == 128
        and named_args["N"] == 1536
    )
    return [config for config in configs if config.kwargs["DESC_A"] == desc_a]


@libentry()
@libtuner(
    configs=with_desc_configs(runtime.get_tuned_config("group_bfgemm")),
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_desc_configs},
)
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
    DESC_A: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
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
                    if DESC_A and K % BLOCK_K == 0:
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
@libtuner(
    configs=with_desc_configs(runtime.get_tuned_config("group_hgemm")),
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_desc_configs},
)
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
    DESC_A: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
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
                    if DESC_A and K % BLOCK_K == 0:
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
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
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
@libtuner(
    configs=with_desc_configs(runtime.get_tuned_config("group_bfgemm")),
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_desc_configs},
)
@triton.jit
def grouped_bfgemm_small_m_kernel(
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
    DESC_A: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    last_problem_end = (tile_idx * 0).to(tl.int64)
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
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        current_problem_end = last_problem_end + num_n_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_n_idx = tile_idx - last_problem_end
                local_m = tl.arange(0, BLOCK_M)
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
                    if DESC_A and K % BLOCK_K == 0:
                        a = tl.load_tensor_descriptor(
                            a_descriptor,
                            [group_start.to(tl.int32), k * BLOCK_K],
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
    core_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    task_idx = core_idx
    last_problem_end = (core_idx * 0).to(tl.int64)
    group_start = (core_idx * 0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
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


@libentry()
@triton.jit
def grouped_hgemm_n_chunk_kernel(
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
    core_idx = tl.program_id(0)
    total_grid = tl.num_programs(0)
    task_idx = core_idx
    last_problem_end = (core_idx * 0).to(tl.int64)
    group_start = (core_idx * 0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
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
                        if K % BLOCK_K == 0 and N % BLOCK_N == 0:
                            b = tl.load(b_ptrs)
                        else:
                            b = tl.load(
                                b_ptrs,
                                mask=mask_k[:, None] & mask_n[None, :],
                                other=0.0,
                            )
                        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)

                    out_ptrs = group_out + offs_m[:, None] * N + offs_n[None, :]
                    if N % BLOCK_N == 0:
                        tl.store(
                            out_ptrs,
                            accumulator.to(tl.float16),
                            mask=mask_m[:, None],
                        )
                    else:
                        tl.store(
                            out_ptrs,
                            accumulator.to(tl.float16),
                            mask=mask_m[:, None] & mask_n[None, :],
                        )
                    task_idx += total_grid
            last_problem_end = current_problem_end
        group_start = group_end


def group_bfgemm(group_A, group_B, group_list, group_out, use_small_m=False):
    M, K = group_A.shape
    group_size, _, N = group_B.shape

    num_aicores = torch.npu.get_device_properties("npu").multi_processor_count // 2
    if use_small_m:
        grouped_bfgemm_small_m_kernel[(num_aicores,)](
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
    if K == 2048 and group_size == 64 and N == 1024:
        grouped_hgemm_n_chunk_kernel[(num_aicores,)](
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
