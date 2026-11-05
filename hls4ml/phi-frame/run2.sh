#!/bin/bash
# lnx4555: rotated vs global phi at more sizes (8x8 and the 16x16 d0 nets come from run.sh), then fixed point for the new nets.
#   cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML && nohup setsid bash hls4ml/phi-frame/run2.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/../.."
export FC_CODE=$PWD/hls4ml/phi-frame/fc OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=../venv/bin/python L=hls4ml/phi-frame/logs T=hls4ml/phi-frame/train.py
CL="--sets ff_cl ff_cl_global" LO="--sets ff_local ff_local_global"
fit() {  # gpu, hidden width, targets for the inner-hit-fit nets; pT always on the per-hit offsets
  $PY $T --hidden $2 $2 --device cuda:$1 --targets $3 $CL > $L/${2}x${2}_cl.log 2>&1 &
  $PY $T --hidden $2 $2 --device cuda:$1 --targets pt $LO > $L/${2}x${2}_pt.log 2>&1 &
  wait
}
(fit 0 64 "d0 z0 phi eta"; fit 0 4 "d0 z0 phi eta") &
(fit 1 16 "z0 phi eta"; fit 1 32 "d0 z0 phi eta") &
wait
for g in "4x4/*.json" "16x16/[zpe]*.json" "32x32/*.json" "64x64/*.json"; do $PY $T --quantize "$g" >> $L/quantize2.log 2>&1; done
touch $L/DONE2
