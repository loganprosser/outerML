#!/bin/sh
# Round 3 on lnx4555 (30 threads per job, 4 jobs = 120): the round-2 winner (Laplace loss + predicted curvature hat_c) at the
# FPGA size 16x16 against the pick (old_cl, Gaussian) in the same harness; z0 Laplace at 16x16. Logs in next-tests/logs/r3_*.log.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-../venv/bin/python}
export OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 TRITON_DEFAULT_FP_FUSION=1
job() { tag=$1; shift; nohup $PY hls4ml/next-tests/train2.py --tag $tag "$@" > hls4ml/next-tests/logs/$tag.log 2>&1 & }
job r3_d0_gauss16   --device cuda:0 --hidden 16 16 --targets d0 --sets d0_old_cl d0_cl_hatc d0_F
job r3_d0_laplace16 --device cuda:0 --hidden 16 16 --targets d0 --sets d0_old_cl d0_cl_hatc d0_F --loss laplace
job r3_z0_gauss16   --device cuda:1 --hidden 16 16 --targets z0 --sets z0_old_cl z0_F
job r3_z0_laplace16 --device cuda:1 --hidden 16 16 --targets z0 --sets z0_old_cl z0_F --loss laplace
wait
