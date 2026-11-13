#!/bin/bash
# lnx4555: cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML && bash hls4ml/reco/l1-vs-offline/emulate/run_emulate.sh test_disp half   [every]
cd "$(dirname "$0")/../../../.."
export FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve MPLCONFIGDIR=/tmp/lap284_mpl RI_PROCS=${RI_PROCS:-8}
../venv/bin/python hls4ml/reco/l1-vs-offline/emulate/run_emulate.py "$@"
