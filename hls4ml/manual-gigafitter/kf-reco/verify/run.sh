#!/bin/bash
# cluster: bash .../kf-reco/verify/run.sh script.py   (verifier scratch; same env as ../run.sh)
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML
G=$O/hls4ml/manual-gigafitter
cd $G/kf-reco/verify
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTHONPATH=$G/kf-reco:$G:$O/small-NN:$O/small-NN/z0d0_64x64:$O/hls4ml/reco/reco-study:$O/hls4ml/reco/kf-holistic
${PY:-$O/../venv/bin/python} "$@"
