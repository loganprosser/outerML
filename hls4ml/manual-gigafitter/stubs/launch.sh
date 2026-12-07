#!/bin/bash
# start claim workers (queue_claim.sh) on lnx4555: 8 on the L40 (GPU 0), 4 on the L4 (GPU 1), each started once fewer than 12 nets train there (train_nets.py of this study and gf.py of the parent study are both counted).
# NOT started by the study that wrote it: the main session launches the 75 runs (jobs.txt).  2 CPU threads per worker.
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/stubs
for g in 0 0 0 0 0 0 0 0 1 1 1 1; do
  while [ $(ps -u lap284 -o args | grep -cE "[v]env/bin/python (train_nets|gf)\.py") -ge 12 ]; do sleep 20; done
  setsid nohup bash queue_claim.sh $g > logs/qc_4555_$RANDOM.log 2>&1 < /dev/null &
  sleep 40
done
