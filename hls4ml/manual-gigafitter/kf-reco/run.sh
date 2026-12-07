#!/bin/bash
# cluster: bash .../manual-gigafitter/kf-reco/run.sh script.py args   (cwd = kf-reco; imports gf.py, evaluate.py, evaluate_seeds.py from manual-gigafitter, read-only)
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML
G=$O/hls4ml/manual-gigafitter
cd $G/kf-reco
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} FC_DATA=data_reco FC_HITS_CSV=$O/hls4ml/reco/reco-hits/filtered_particles_reco.csv \
  MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl PYTHONPATH=$G/kf-reco:$G:$O/small-NN:$O/small-NN/z0d0_64x64:$O/hls4ml/reco/reco-study:$O/hls4ml/reco/kf-holistic
${PY:-$O/../venv/bin/python} "$@"
