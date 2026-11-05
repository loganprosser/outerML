#!/bin/bash
# Reco study after fits.py: datasets with the G fit as the base (swap.py); nets 8x8..64x64 x 4 input sets x 5 targets x 3 lr x 3 seeds
# (L40: 8x8 then 64x64; L4: 16x16 then 32x32) while the BDT scan runs on the CPUs; then the fixed-point calibration.
# Run from claude_autorun/outerML:  nohup bash hls4ml/reco/reco-study/run_g.sh > hls4ml/reco/reco-study/run_g.log 2>&1 &
set -x
export FC_DATA=data_recog FC_RUNS=runs_recog FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64 MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python
RS=hls4ml/reco/reco-study
mkdir -p $RS/logs
$PY $RS/swap.py || exit 1
gpu() { for h in "$@"; do CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 $PY $RS/train_g.py --hidden ${h/x/ } --device cuda > $RS/logs/train_$h.log 2>&1; done; }
GPU=0 gpu 8x8 64x64 &
GPU=1 gpu 16x16 32x32 &
OMP_NUM_THREADS=40 $PY $RS/bdt_g.py --nthread 40 > $RS/logs/bdt.log 2>&1 &
wait
for h in 8x8 16x16 32x32 64x64; do OMP_NUM_THREADS=4 $PY $RS/quant_g.py "$h/*.json" > $RS/logs/quant_$h.log 2>&1; done
echo ALL_DONE
