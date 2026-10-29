#!/bin/sh
# Round 2 on lnx4555 (30 threads per job, 4 jobs = 120): the predicted shape per view (out-of-fold r1_shape nets: curvature and
# phi for d0, eta for z0) as inputs, Gaussian and Laplace loss. Needs: features.py --hat r1_shape. Logs in next-tests/logs/r2_*.log.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-../venv/bin/python}
export OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 TRITON_DEFAULT_FP_FUSION=1
job() { tag=$1; shift; nohup $PY hls4ml/next-tests/train2.py --tag $tag "$@" > hls4ml/next-tests/logs/$tag.log 2>&1 & }
D0="d0_old_cl d0_F d0_cl_hatc d0_cl_hatcphi d0_F_hatcphi"
Z0="z0_old_cl z0_F z0_cl_hateta z0_F_hateta"
job r2_d0_gauss   --device cuda:0 --hidden 64 64 --targets d0 --sets $D0
job r2_d0_laplace --device cuda:0 --hidden 64 64 --targets d0 --sets $D0 --loss laplace
job r2_z0_gauss   --device cuda:1 --hidden 64 64 --targets z0 --sets $Z0
job r2_z0_laplace --device cuda:1 --hidden 64 64 --targets z0 --sets $Z0 --loss laplace
wait
