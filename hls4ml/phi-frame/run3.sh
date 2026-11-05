#!/bin/bash
# lnx4555: rotated vs global phi with 10 fresh seeds per version, every parameter at 8x8 and 16x16 (runs10/), then fixed point.
#   cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML && nohup setsid bash hls4ml/phi-frame/run3.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/../.."
export FC_CODE=$PWD/hls4ml/phi-frame/fc FC_RUNS=$PWD/hls4ml/phi-frame/runs10 PHI_SEEDS=11,12,13,14,15,16,17,18,19,20
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=../venv/bin/python L=hls4ml/phi-frame/logs T=hls4ml/phi-frame/train.py
fit() {  # gpu, hidden width; pT on the per-hit offsets, the others on the inner-hit fits
  $PY $T --hidden $2 $2 --device cuda:$1 --targets d0 z0 phi eta --sets ff_cl ff_cl_global > $L/s10_${2}_cl.log 2>&1 &
  $PY $T --hidden $2 $2 --device cuda:$1 --targets pt --sets ff_local ff_local_global > $L/s10_${2}_pt.log 2>&1 &
  wait
}
fit 0 8 &
fit 1 16 &
wait
$PY $T --quantize "*/*.json" > $L/s10_quantize.log 2>&1
touch $L/DONE3
