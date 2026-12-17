#!/bin/bash
# Track 1 variant sweep: 100 synthetic test forms + 3 real demo forms, A40.
set -x
PY=/workspace/venv/bin/python
N=100
USE_HUB_KERNELS=NO $PY bench4b.py --variant naive --test-forms $N --tag v0_naive_refkernels
$PY bench4b.py --variant naive --test-forms $N --tag v1_naive_hubkernels
$PY bench4b.py --variant lastlogit --test-forms $N --tag v2_letterhead
$PY bench4b.py --variant batched --chunk 16 --test-forms $N --tag v3_batched
$PY bench4b.py --variant batched --prefix --test-forms $N --tag v4_prefix
for q in int8wo int8dq int4wo; do $PY bench4b.py --variant batched --prefix --quant $q --test-forms $N --tag v5_prefix_$q; done
$PY bench4b.py --variant batched --prefix --compile --bucket 64 --test-forms $N --warmup 10 --tag v6_prefix_compile
echo SWEEP_DONE
