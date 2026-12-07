#!/bin/bash
# cluster: bash run.sh script.py args  (cwd = nnbox; env as boxcheap/run.sh + boxcheap on the path; everything outside nnbox read-only)
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML; R=$O/hls4ml/reco
cd $R/kf-next/nnbox
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FC_DATA=data_reco MPLCONFIGDIR=/nfs/cms/tracktrigger/logan/claude_autorun/tmp_mpl RI_PROCS=${RI_PROCS:-14} L1_SNAP=1 \
  PYTHONPATH=$R/kf-next/nnbox:$R/kf-next/boxcheap:$R/kf-next/boxfast:$O/hls4ml/manual-gigafitter/stubs:$O/hls4ml/kalman/kf-nn:$R/kf-improve:$R/kf-holistic:$O/small-NN:$O/small-NN/z0d0_64x64:$R/reco-study:$R/reco-improve:$R/l1-vs-offline/emulate:$O/hls4ml/manual-gigafitter
${PY:-$O/../venv/bin/python} "$@"
