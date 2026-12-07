#!/bin/bash
# start claim workers (queue_claim.sh) for the 50 runs of jobs.txt on lnx4555:  bash launch.sh [W0 W1]   (W0 workers on GPU 0 = L40, W1 on GPU 1 = L4; default 6 and 3)
# a run holds ~4 GB of GPU memory (smoke test: peak 3.8 GB allocated) and about 2 CPU threads; a new worker starts only while fewer than $MAXRUN gfu.py runs of this user are training (counted by "bin/python gfu.py data")
# (default 9). Each worker takes the next unclaimed line, so killing workers loses at most the runs in flight (their claims/NAME stay: rmdir claims/NAME to re-queue).
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/upgrade
mkdir -p logs claims runs
W0=${1:-6}; W1=${2:-3}; MAXRUN=${MAXRUN:-9}
for g in $(printf '0 %.0s' $(seq 1 $W0)) $(printf '1 %.0s' $(seq 1 $W1)); do
  while [ $(ps -u $(id -un) -o args | grep -c "[b]in/python gfu.py data") -ge $MAXRUN ]; do sleep 20; done
  setsid nohup bash queue_claim.sh $g > logs/qc_${g}_$RANDOM.log 2>&1 < /dev/null &
  sleep 40
done
