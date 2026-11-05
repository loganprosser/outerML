#!/bin/bash
# waits for run_g.sh (round 1) and fits2.py (round-2 base), then analyzes round 1 and starts round 2 (run_r2.sh)
RS=hls4ml/reco/reco-study
until grep -q ALL_DONE $RS/run_g.log && grep -q "^train_disp" $RS/fits2.log; do sleep 60; done
FC_DATA=data_recog FC_RUNS=runs_recog PYTHONPATH=small-NN:small-NN/z0d0_64x64 MPLCONFIGDIR=/tmp/lap284_mpl ../venv/bin/python $RS/analyze.py > $RS/logs/analyze.log 2>&1
bash $RS/run_r2.sh > $RS/run_r2.log 2>&1
