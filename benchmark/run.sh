#!/bin/bash
pytest test_group_bfgemm_perf.py -s -v --shape_file=core_shapes.yaml "$@" 2>&1 | tee output.txt
python3 parse_output.py output.txt
