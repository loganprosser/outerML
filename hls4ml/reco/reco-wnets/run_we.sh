#!/bin/bash
# Error-aware input study: 5 sets x 5 targets x 3 lr x 10 seeds (750 nets) at 4x4, 8x8, 16x16. Seeds 42/1337/2024 on the L4 (GPU 1), seeds 1001-1007 on the L40
# (GPU 0), 3 sizes concurrently per GPU, 1 CPU thread per process (6 threads in all); then quantization of everything (3 threads).
# Run from claude_autorun/outerML:  nohup bash hls4ml/reco/reco-wnets/run_we.sh > hls4ml/reco/reco-wnets/logs/run_we.log 2>&1 &
set -x
export FC_DATA=data_recowe FC_RUNS=runs_recowe FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-wnets MPLCONFIGDIR=/tmp/lap284_mpl OMP_NUM_THREADS=1
PY=../venv/bin/python
RW=hls4ml/reco/reco-wnets
LG=$RW/logs
for h in 4x4 8x8 16x16; do
  (CUDA_VISIBLE_DEVICES=1 $PY $RW/train_we.py --hidden ${h/x/ } --device cuda > $LG/trainwe_$h.log 2>&1) &
  (FC_SEEDS=1001,1002,1003,1004,1005,1006,1007 CUDA_VISIBLE_DEVICES=0 $PY $RW/train_we.py --hidden ${h/x/ } --device cuda > $LG/trainwes_$h.log 2>&1) &
done
wait
for h in 4x4 8x8 16x16; do $PY $RW/quant_we.py "$h/*.json" > $LG/quantwe_$h.log 2>&1 & done
wait
echo ALL_DONE
