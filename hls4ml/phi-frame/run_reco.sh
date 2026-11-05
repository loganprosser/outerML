#!/bin/bash
# lnx4555: run3.sh on reco (ph2) hits. Global phi column for fpga-config/data_reco (data_reco/), then rotated vs global phi,
# 10 seeds per version, every parameter at 8x8 and 16x16 (runs10_reco/), fixed point, compare.py and bars.py. L4 only.
#   cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML && nohup setsid bash hls4ml/phi-frame/run_reco.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/../.."
export PF_TAG=_reco FC_CODE=$PWD/hls4ml/fpga-config FC_RUNS=$PWD/hls4ml/phi-frame/runs10_reco FC_CLIP_WIDTHS=75 \
  FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PHI_SEEDS=11,12,13,14,15,16,17,18,19,20
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH=small-NN:small-NN/z0d0_64x64 MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python L=hls4ml/phi-frame/logs T=hls4ml/phi-frame/train.py
$PY hls4ml/phi-frame/data.py > $L/reco_data.log 2>&1 && $PY hls4ml/phi-frame/data.py --assemble >> $L/reco_data.log 2>&1 || exit 1
for H in 8 16; do  # pT on the per-hit offsets, the others on the inner-hit fits
  $PY $T --hidden $H $H --device cuda --targets d0 z0 phi eta --sets ff_cl ff_cl_global > $L/reco_${H}_cl.log 2>&1 &
  $PY $T --hidden $H $H --device cuda --targets pt --sets ff_local ff_local_global > $L/reco_${H}_pt.log 2>&1 &
  wait
done
$PY $T --quantize "*/*.json" > $L/reco_quantize.log 2>&1
$PY hls4ml/phi-frame/compare.py > $L/reco_compare.log 2>&1 && $PY hls4ml/phi-frame/bars.py >> $L/reco_compare.log 2>&1
touch $L/DONE_RECO
