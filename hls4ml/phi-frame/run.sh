#!/bin/bash
# lnx4555: the 8x8 nets (all five targets, all six input sets) on the L40 and the 16x16 d0 nets on the L4, then fixed point.
#   cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML && nohup setsid bash hls4ml/phi-frame/run.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/../.."
export FC_CODE=$PWD/hls4ml/phi-frame/fc OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=../venv/bin/python L=hls4ml/phi-frame/logs
mkdir -p $L
$PY hls4ml/phi-frame/train.py --hidden 8 8 --device cuda:0 > $L/8x8.log 2>&1 &
$PY hls4ml/phi-frame/train.py --hidden 16 16 --device cuda:1 --targets d0 --sets ff_cl ff_cl_global ff_cl_nophi > $L/16x16.log 2>&1 &
wait
$PY hls4ml/phi-frame/train.py --quantize > $L/quantize.log 2>&1
touch $L/DONE
