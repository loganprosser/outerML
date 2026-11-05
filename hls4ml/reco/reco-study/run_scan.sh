#!/bin/bash
# net size scan on reco hits without the weighted fit (scan.py): L40 16x16, 64x64, 256x256; L4 32x32, 128x128. Float only.
# Run from claude_autorun/outerML:  setsid nohup bash hls4ml/reco/reco-study/run_scan.sh > hls4ml/reco/reco-study/run_scan.log 2>&1 &
set -x
export FC_DATA=data_recofit FC_RUNS=runs_recoscan FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python
RS=hls4ml/reco/reco-study
mkdir -p $RS/logs_scan
gpu() { for h in "$@"; do CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 $PY $RS/scan.py --hidden ${h/x/ } --device cuda > $RS/logs_scan/train_$h.log 2>&1; done; }
GPU=0 gpu 16x16 64x64 256x256 &
GPU=1 gpu 32x32 128x128 &
wait
echo ALL_DONE
