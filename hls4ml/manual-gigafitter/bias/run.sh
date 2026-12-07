#!/bin/bash
# cluster: bash .../manual-gigafitter/bias/run.sh script.py args   (cwd = bias; imports the manual-gigafitter modules read-only; <= 16 processes)
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML
M=$O/hls4ml/manual-gigafitter
cd $M/bias
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} FC_DATA=data_reco FC_HITS_CSV=$O/hls4ml/reco/reco-hits/filtered_particles_reco.csv \
  MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl PYTHONPATH=$M/bias:$M:$O/small-NN:$O/small-NN/z0d0_64x64:$O/hls4ml/reco/reco-study:$O/hls4ml/reco/kf-holistic
${PY:-$O/../venv/bin/python} "$@"
