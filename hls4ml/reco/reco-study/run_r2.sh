#!/bin/bash
# Round 2 (after fits2.py and run_g.sh): nets and BDTs on the R2 base (robust hit-error-weighted fit on both sensors),
# 8x8 then 32x32 on the L40, 16x16 on the L4, BDT scan on the CPUs; fixed-point calibration; analysis.
# Run from claude_autorun/outerML:  setsid nohup bash hls4ml/reco/reco-study/run_r2.sh > hls4ml/reco/reco-study/run_r2.log 2>&1 &
set -x
export FC_DATA=data_recor2 FC_RUNS=runs_recor2 FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64 MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python
RS=hls4ml/reco/reco-study
mkdir -p $RS/logs_r2
gpu() { for h in "$@"; do CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 $PY $RS/train_g.py --hidden ${h/x/ } --device cuda > $RS/logs_r2/train_$h.log 2>&1; done; }
GPU=0 gpu 8x8 32x32 &
GPU=1 gpu 16x16 &
OMP_NUM_THREADS=40 $PY $RS/bdt_g.py --nthread 40 > $RS/logs_r2/bdt.log 2>&1 &
wait
for h in 8x8 16x16 32x32; do OMP_NUM_THREADS=4 $PY $RS/quant_g.py "$h/*.json" > $RS/logs_r2/quant_$h.log 2>&1; done
$PY $RS/analyze.py > $RS/logs_r2/analyze.log 2>&1
echo ALL_DONE
