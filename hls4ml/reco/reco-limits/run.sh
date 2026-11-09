#!/bin/bash
# lnx4555: the limits and the box-error z0 test side by side, then the figures and tables.
#   cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML && nohup setsid bash hls4ml/reco/reco-limits/run.sh > hls4ml/reco/reco-limits/run.log 2>&1 &
# (sim_errors.npz comes from sim_errors.py on the Mac: the sim-hit runs live only there)
cd "$(dirname "$0")/../../.."
export FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve MPLCONFIGDIR=/tmp/lap284_mpl RL_PROCS=48
PY=../venv/bin/python RL=hls4ml/reco/reco-limits
$PY $RL/limits.py > $RL/limits.log 2>&1 &
$PY $RL/zbox.py > $RL/zbox.log 2>&1 &
wait
OMP_NUM_THREADS=8 $PY $RL/plots.py && echo ALL_DONE
