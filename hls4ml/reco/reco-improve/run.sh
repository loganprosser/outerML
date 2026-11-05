#!/bin/bash
# lnx4555, after extract.py: every fit variant on the muon test and training rows and on ttbar PU200, then the scores.
#   cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML && nohup setsid bash hls4ml/reco/reco-improve/run.sh > hls4ml/reco/reco-improve/run.log 2>&1 &
cd "$(dirname "$0")/../../.."
export FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve MPLCONFIGDIR=/tmp/lap284_mpl
PY=../venv/bin/python RI=hls4ml/reco/reco-improve
$PY $RI/run_fits.py "$@" && OMP_NUM_THREADS=8 $PY $RI/evaluate.py && echo ALL_DONE
