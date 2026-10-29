#!/bin/sh
# Round 1 on lnx4555 (16 threads per job, 7 jobs: ~112 of the 192): oracles (how much a perfect shape per view is worth),
# Laplace loss, depth, and the cross-fitted shape nets for round 2. Logs in next-tests/logs/r1_*.log.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-../venv/bin/python}
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 TRITON_DEFAULT_FP_FUSION=1
mkdir -p hls4ml/next-tests/logs
job() { tag=$1; shift; nohup $PY hls4ml/next-tests/train2.py --tag $tag "$@" > hls4ml/next-tests/logs/$tag.log 2>&1 & }
job r1_d0_oracle  --device cuda:0 --hidden 64 64 --targets d0 --sets d0_old_cl d0_F d0_cl_orc d0_cl_orphi d0_cl_orcphi d0_F_orcphi
job r1_d0_laplace --device cuda:0 --hidden 64 64 --targets d0 --sets d0_old_cl d0_F d0_A --loss laplace
job r1_d0_deep32  --device cuda:0 --hidden 32 32 32 --targets d0 --sets d0_old_cl d0_F
job r1_d0_deep64  --device cuda:0 --hidden 64 64 64 --targets d0 --sets d0_old_cl d0_F
job r1_z0_oracle  --device cuda:1 --hidden 64 64 --targets z0 --sets z0_old_cl z0_F z0_cl_oreta z0_F_oreta
job r1_z0_laplace --device cuda:1 --hidden 64 64 --targets z0 --sets z0_old_cl z0_F --loss laplace
job r1_shape      --device cuda:1 --hidden 64 64 --targets pt phi eta --sets shape_local_cl --lrs 0.001 --seeds 42 --crossfit 5
wait
