#!/bin/bash
# W-based nets: train_g.py (unchanged) on data_recow, 8x8 and 16x16 (both on the L4, GPU 1; the L40 was in use by another user), then quant_g.py.
# Run from claude_autorun/outerML:  nohup bash hls4ml/reco/reco-wnets/run_w.sh > hls4ml/reco/reco-wnets/logs/run_w.log 2>&1 &
set -x
export FC_DATA=data_recow FC_RUNS=runs_recow FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64 MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python
RS=hls4ml/reco/reco-study
LG=hls4ml/reco/reco-wnets/logs
for h in 8x8 16x16; do (CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $PY $RS/train_g.py --hidden ${h/x/ } --device cuda > $LG/train_$h.log 2>&1) & done
wait
for h in 8x8 16x16; do OMP_NUM_THREADS=4 $PY $RS/quant_g.py "$h/*.json" > $LG/quant_$h.log 2>&1; done
echo ALL_DONE
