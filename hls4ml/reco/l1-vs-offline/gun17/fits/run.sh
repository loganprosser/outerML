#!/bin/bash
# cluster: bash .../gun17/fits/run.sh script.py args    (env as reco-improve/run.sh; at most 8 processes)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv MPLCONFIGDIR=/tmp/lap284_mpl RI_PROCS=${RI_PROCS:-8} \
  PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve:hls4ml/reco/l1-vs-offline/emulate
G=hls4ml/reco/l1-vs-offline/gun17/fits
../venv/bin/python $G/"$@"
