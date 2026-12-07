#!/bin/bash
# cluster: bash .../manual-gigafitter/stubs/run.sh script.py args   (cwd = stubs; env of kalman-gigafit-misunderstand-test/run.sh (kf-nn feat.py, kf-holistic, kf-improve) + manual-gigafitter (gf.py))
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML; R=$O/hls4ml/reco
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/linear
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} FC_DATA=data_reco MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl RI_PROCS=${RI_PROCS:-8} L1_SNAP=1 \
  PYTHONPATH=$O/hls4ml/manual-gigafitter/stubs:$O/hls4ml/kalman/kf-nn:$R/kf-improve:$R/kf-holistic:$O/small-NN:$O/small-NN/z0d0_64x64:$R/reco-study:$R/reco-improve:$R/l1-vs-offline/emulate:$O/hls4ml/manual-gigafitter
${PY:-$O/../venv/bin/python} "$@"
