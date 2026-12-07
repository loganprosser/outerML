#!/bin/bash
# cluster: bash .../manual-gigafitter/recipe/run.sh script.py args   (cwd = recipe; imports upgrade/, bias/ and manual-gigafitter modules read-only; CPU only)
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML
M=$O/hls4ml/manual-gigafitter
cd $M/recipe
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} FC_DATA=data_reco FC_HITS_CSV=$O/hls4ml/reco/reco-hits/filtered_particles_reco.csv \
  MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl PYTHONPATH=$M/recipe:$M/upgrade:$M/bias:$M:$O/small-NN:$O/small-NN/z0d0_64x64:$O/hls4ml/reco/reco-study:$O/hls4ml/reco/kf-holistic
${PY:-$O/../venv/bin/python} "$@"
