#!/bin/sh
# Round 5 on lnx4555: the realistic chain. The FPGA pT net (8x8 on ff_local) (cross-fitted, test in fixed point) gives hat_pt;
# then 16x16 Laplace d0 nets with and without it (lr grid extended to 0.01: 0.003 was the edge in round 3). Logs: logs/r5_*.log.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-../venv/bin/python}
export OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 TRITON_DEFAULT_FP_FUSION=1
L=hls4ml/next-tests/logs
$PY hls4ml/next-tests/train2.py --tag r5_pt8 --device cuda:0 --hidden 8 8 --targets pt --sets shape_local --lrs 0.003 --seeds 42 --crossfit 5 > $L/r5_pt8.log 2>&1 || exit 1
$PY hls4ml/next-tests/features.py --hat r5_pt8 pt >> $L/r5_pt8.log 2>&1 || exit 1
LRS="--lrs 0.01 0.003 0.001"
nohup $PY hls4ml/next-tests/train2.py --tag r5_d0_lap16 --device cuda:0 --hidden 16 16 --targets d0 --sets d0_old_cl d0_cl_hatc --loss laplace $LRS > $L/r5_d0_lap16.log 2>&1 &
nohup $PY hls4ml/next-tests/train2.py --tag r5_d0_gauss16 --device cuda:1 --hidden 16 16 --targets d0 --sets d0_old_cl d0_cl_hatc $LRS > $L/r5_d0_gauss16.log 2>&1 &
wait
