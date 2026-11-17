#!/bin/bash
# Size scan 32x32, 64x64, 128x128 (sets A B C E2 F, 5 targets, 3 lr, 10 seeds = 750 nets each). GPU 0 (L40): 128x128 and 32x32; GPU 1 (L4): 64x64.
# Run from claude_autorun/outerML:  nohup bash hls4ml/reco/reco-wnets/run_wf_scan.sh > hls4ml/reco/reco-wnets/logs/run_wf_scan.log 2>&1 &
set -x
export FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-wnets MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python
RW=hls4ml/reco/reco-wnets
LG=$RW/logs
run() { CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 $PY $RW/train_wf_scan.py --hidden $2 $2 --device cuda > $LG/trainscan_$2.log 2>&1; }
run 0 128 &
run 1 64 &
run 0 32 &
wait
for h in 32x32 64x64 128x128; do OMP_NUM_THREADS=2 $PY $RW/quant_wf.py "$h/*_[ABCEF]*_lr*.json" > $LG/quantscan_$h.log 2>&1; done
echo ALL_DONE
