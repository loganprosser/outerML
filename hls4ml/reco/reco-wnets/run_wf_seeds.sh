#!/bin/bash
# 7 more seeds (1001-1007) for the eligible sets, 4x4 8x8 16x16 concurrently on the L40 (GPU 0), then quantization of the new nets.
# Run from claude_autorun/outerML:  nohup bash hls4ml/reco/reco-wnets/run_wf_seeds.sh > hls4ml/reco/reco-wnets/logs/run_wf_seeds.log 2>&1 &
set -x
export FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-wnets MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python
RW=hls4ml/reco/reco-wnets
LG=$RW/logs
for h in 4x4 8x8 16x16; do (CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 $PY $RW/train_wf_seeds.py --hidden ${h/x/ } --device cuda > $LG/trainwfs_$h.log 2>&1) & done
wait
for h in 4x4 8x8 16x16; do OMP_NUM_THREADS=2 $PY $RW/quant_wf.py "$h/*_seed100?.json" > $LG/quantwfs_$h.log 2>&1; done
echo ALL_DONE
