#!/bin/bash
# cluster: bash .../manual-gigafitter/run.sh script.py args   (cwd = manual-gigafitter; env of kalman/kf-nn/run.sh plus kf-nn itself)
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML; R=$O/hls4ml/reco
cd $O/hls4ml/kalman/kalman-gigafit-misunderstand-test
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} FC_DATA=data_reco MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl RI_PROCS=${RI_PROCS:-24} L1_SNAP=1 \
  PYTHONPATH=$O/hls4ml/kalman/kalman-gigafit-misunderstand-test:$O/hls4ml/kalman/kf-nn:$R/kf-improve:$R/kf-holistic:$O/small-NN:$O/small-NN/z0d0_64x64:$R/reco-study:$R/reco-improve:$R/l1-vs-offline/emulate
${PY:-$O/../venv/bin/python} "$@"
