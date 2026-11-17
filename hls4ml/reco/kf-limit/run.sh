#!/bin/bash
# cluster: bash .../kf-limit/run.sh script.py args   (env as kf-holistic/run.sh; RI_PROCS default 24, max 24 on this shared machine)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl RI_PROCS=${RI_PROCS:-24} \
  PYTHONPATH=hls4ml/reco/kf-limit:hls4ml/reco/kf-holistic:hls4ml/reco/kf-improve:small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve:hls4ml/reco/l1-vs-offline/emulate
../venv/bin/python hls4ml/reco/kf-limit/"$@"
