#!/bin/bash
# Feature study: 10 input sets x 5 targets x 3 lr x 3 seeds (450 nets) at 4x4, 8x8, 16x16, concurrently on the L4 (GPU 1), then quantization.
# Run from claude_autorun/outerML:  nohup bash hls4ml/reco/reco-wnets/run_wf.sh > hls4ml/reco/reco-wnets/logs/run_wf.log 2>&1 &
set -x
export FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-wnets MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python
RW=hls4ml/reco/reco-wnets
LG=$RW/logs
for h in 4x4 8x8 16x16; do (CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 $PY $RW/train_wf.py --hidden ${h/x/ } --device cuda > $LG/trainwf_$h.log 2>&1) & done
wait
for h in 4x4 8x8 16x16; do OMP_NUM_THREADS=2 $PY $RW/quant_wf.py "$h/*.json" > $LG/quantwf_$h.log 2>&1; done
echo ALL_DONE
