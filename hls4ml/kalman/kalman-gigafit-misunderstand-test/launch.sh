#!/bin/bash
# start claim workers (queue_claim.sh):  lnx4555: bash launch.sh 4555  (8 on the L40, 4 on the L4, each started once fewer than 12 nets train there)
#                                        lnx7188: bash launch.sh 7188  (4 per V100, cu126 venv; 5+ runs out of memory)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kalman-gigafit-misunderstand-test
if [ "$1" = 7188 ]; then
  for g in 0 0 0 0 1 1 1 1; do
    PY=/nfs/cms/tracktrigger/logan/claude_autorun/venv_v100/bin/python setsid nohup bash queue_claim.sh $g > logs/qc_7188_$RANDOM.log 2>&1 < /dev/null &
    sleep 20
  done
else
  for g in 0 0 0 0 0 0 0 0 1 1 1 1; do
    while [ $(ps -u lap284 -o args | grep -c "[v]env/bin/python gf.py") -ge 12 ]; do sleep 20; done
    setsid nohup bash queue_claim.sh $g > logs/qc_4555_$RANDOM.log 2>&1 < /dev/null &
    sleep 40
  done
fi
