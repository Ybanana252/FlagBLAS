#!/bin/bash
set -euo pipefail

PHYSICAL_NPU="${1:-4}"
case "$PHYSICAL_NPU" in
  4|5) ;;
  *)
    echo "Usage: bash run.sh [4|5]" >&2
    echo "Only physical NPUs 4 and 5 are allocated to this project." >&2
    exit 2
    ;;
esac

FLAGBLAS_ROOT=/root/ywb/FlagBLAS-lab

export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_NPU"
export PYTHONPATH="$FLAGBLAS_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$FLAGBLAS_ROOT/benchmark"

python3 -c '
import importlib.metadata as metadata
import os
import torch
import torch_npu

ascend = [
    ep for ep in metadata.entry_points().select(group="triton.backends")
    if ep.name == "ascend"
]
if len(ascend) != 1:
    raise RuntimeError(
        "FlagTree is missing the triton.backends Ascend entry point; "
        "install the Ascend FlagTree package before running this benchmark."
    )
try:
    import shmem
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "cann-shmem is not installed; install its Python 3.11 aarch64 package "
        "before running this benchmark."
    ) from exc
import triton
if torch.npu.device_count() != 1:
    raise RuntimeError(
        f"expected exactly one visible NPU, got {torch.npu.device_count()}"
    )
physical_npu = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
print(
    f"physical_npu={physical_npu} "
    f"logical_npu=0 device={torch.npu.get_device_name(0)} "
    f"triton={triton.__version__}"
)
'

pytest test_group_bfgemm_perf.py::test_perf_group_gemm_bf16 \
  -s -v --shape_file=core_shapes.yaml 2>&1 \
  | tee output.txt
python3 parse_output.py output.txt
