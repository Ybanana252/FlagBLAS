#!/bin/bash
if [ "${BLAS_VENDOR:-}" = "ascend" ] || [ "${1:-}" = "4" ] || [ "${1:-}" = "5" ]; then
  exec bash "$(dirname "$0")/run_ascend.sh" "$@"
fi

pytest test_group_bfgemm_perf.py -s -v --shape_file=core_shapes.yaml "$@" 2>&1 | tee output.txt
python3 parse_output.py output.txt
