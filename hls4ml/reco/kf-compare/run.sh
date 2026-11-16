#!/bin/bash
# cluster: bash .../kf-compare/run.sh script.py args   (env as gun17/fits/run.sh; RI_PROCS default 32)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv MPLCONFIGDIR=/tmp/lap284_mpl RI_PROCS=${RI_PROCS:-32} \
  PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve:hls4ml/reco/l1-vs-offline/emulate
../venv/bin/python hls4ml/reco/kf-compare/"$@"
