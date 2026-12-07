#!/bin/bash
# cluster: bash .../manual-gigafitter/upgrade/run.sh script.py args   (cwd = upgrade; env of reco-study/lin.py; imports manual-gigafitter's evaluate.py etc., read-only)
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML
cd $O/hls4ml/manual-gigafitter/upgrade
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} FC_DATA=data_reco FC_HITS_CSV=$O/hls4ml/reco/reco-hits/filtered_particles_reco.csv \
  MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl PYTHONPATH=$O/hls4ml/manual-gigafitter/upgrade:$O/hls4ml/manual-gigafitter:$O/small-NN:$O/small-NN/z0d0_64x64:$O/hls4ml/reco/reco-study:$O/hls4ml/reco/kf-holistic
${PY:-$O/../venv/bin/python} "$@"
