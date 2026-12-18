import random
from typing import Generator

import pytest
import torch

import flag_blas
from benchmark.test_group_tf32gemm_perf import GroupGemmBenchmark
from flag_blas.utils import shape_utils

SEED = 50


def torch_grouped_mm(
    group_A,
    group_B,
    group_list,
    group_out,
    **kwargs,
):
    return torch._grouped_mm(group_A, group_B, offs=group_list)


def flag_grouped_mm(
    group_A, group_B, group_list, group_out, flag_out, **kwargs
):
    return flag_blas.group_mm(group_A, kwargs.get("flag_B", group_B), group_list)


class GroupedMmBenchmark(GroupGemmBenchmark):
    correctness_reference = "torch._grouped_mm"

    def set_more_metrics(self):
        return ["tflops", "gbps"]

    def get_input_iter(self, cur_dtype) -> Generator:
        random.seed(SEED)
        for k, e, n in self.shapes:
            m_list = [random.randint(1, 4096) for _ in range(e)]
            total_M = sum(m_list)
            group_A = torch.randn(total_M, k, dtype=cur_dtype, device=self.device)
            group_B = torch.randn(e, k, n, dtype=cur_dtype, device=self.device)
            group_list = torch.tensor(
                m_list, dtype=torch.int32, device=self.device
            ).cumsum(0, dtype=torch.int32)
            group_out = torch.empty(total_M, n, dtype=cur_dtype, device=self.device)
            flag_out = torch.empty_like(group_out)
            flag_B = group_B
            if cur_dtype == torch.float32:
                flag_B = group_B.transpose(1, 2).contiguous().transpose(1, 2)

            yield group_A, group_B, group_list, group_out, {
                "flag_out": flag_out,
                "flag_B": flag_B,
                "group_size": e,
                "M": total_M,
                "N": n,
                "K": k,
            }

    def get_tflops(self, op, *args, **kwargs):
        group_A, group_B = args[0], args[1]
        return 2 * group_A.shape[0] * group_B.shape[1] * group_B.shape[2]

    def get_gbps(self, args, latency):
        group_A, group_B, group_list, group_out = args[:4]
        io_amount = (
            shape_utils.size_in_bytes(group_A)
            + shape_utils.size_in_bytes(group_B)
            + shape_utils.size_in_bytes(group_list)
            + shape_utils.size_in_bytes(group_out)
        )
        return io_amount * 1e-9 / (latency * 1e-3)


def run_groupedmm(dtype, tolerance):
    bench = GroupedMmBenchmark(
        op_name="group_gemm",
        torch_op=torch_grouped_mm,
        gems_op=flag_grouped_mm,
        dtypes=[dtype],
    )
    bench.init_user_config()
    for cur_dtype in bench.to_bench_dtypes:
        for A, B, group_list, group_out, kwargs in bench.get_input_iter(cur_dtype):
            torch_result = torch_grouped_mm(A, B, group_list, group_out, **kwargs)
            gems_result = flag_grouped_mm(A, B, group_list, group_out, **kwargs)
            reduce_dim = kwargs["K"] if cur_dtype == torch.float32 else 1
            bench.validate_results(torch_result, gems_result, reduce_dim, tolerance=tolerance)
    bench.run()


@pytest.mark.group_gemm
def test_perf_groupedmm_bf16():
    run_groupedmm(torch.bfloat16, 1e-1)


@pytest.mark.group_gemm
def test_perf_groupedmm_fp16():
    run_groupedmm(torch.float16, 1e-1)


@pytest.mark.group_gemm
def test_perf_groupedmm_tf32():
    torch.backends.cuda.matmul.allow_tf32 = True
    run_groupedmm(torch.float32, 1e-3)
