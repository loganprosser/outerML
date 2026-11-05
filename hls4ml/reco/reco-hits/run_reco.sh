#!/bin/bash
# The FPGA d0 / z0 nets on reco (ph2) hits, on lnx4555: datasets (fpga-config data.py, truth.py, classic.py with the reco CSV),
# then d0 16x16 and z0 8x8 on four input sets, one GPU each, then the holdout fixed-point calibration.
# Run from claude_autorun/outerML:  nohup bash hls4ml/reco/reco-hits/run_reco.sh > hls4ml/reco/reco-hits/run_reco.log 2>&1 &
set -x
export FC_DATA=data_reco FC_RUNS=runs_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv
export PYTHONPATH=small-NN:small-NN/z0d0_64x64 MPLCONFIGDIR=/tmp/lap284_mpl OMP_NUM_THREADS=16
PY=../venv/bin/python
FC=hls4ml/fpga-config
mkdir -p $FC/logs_reco
$PY $FC/data.py  # its last check compares with the truth-hit datasets, which are not on this machine: fails after saving
$PY $FC/truth.py && $PY $FC/classic.py || exit 1
SETS="ff ff_cl ff_local ff_local_cl"
CUDA_VISIBLE_DEVICES=0 $PY $FC/train.py --hidden 16 16 --targets d0 --sets $SETS --device cuda > $FC/logs_reco/train_d0_16x16.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY $FC/train.py --hidden 8 8 --targets z0 --sets $SETS --device cuda > $FC/logs_reco/train_z0_8x8.log 2>&1 &
wait
$PY $FC/quantize.py "16x16/*.json" > $FC/logs_reco/quantize_16x16.log 2>&1
$PY $FC/quantize.py "8x8/*.json" > $FC/logs_reco/quantize_8x8.log 2>&1
echo ALL_DONE
