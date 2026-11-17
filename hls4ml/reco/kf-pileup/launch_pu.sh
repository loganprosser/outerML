#!/bin/bash
# cluster, outside the container: bash launch_pu.sh [PARALLEL=16]   queue of all PU shards (4 threads each) via xargs -P; resumable (run_sample.sh markers)
R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup
P=${1:-16}
mkdir -p $R/samples; cd $R/samples
{ for k in 0 1 2 3 4 5 6 7; do echo "puA_s$k mugun 2 30 250 $((100+k))"; done
  for k in 0 1 2 3 4 5 6 7; do echo "puB_s$k mugun 30 200 250 $((200+k))"; done
  for k in 0 1 2 3 4 5 6 7 8 9; do echo "tt_s$k ttbar 0 0 100 $((300+k))"; done; } > $R/samples/queue.txt
cat $R/samples/queue.txt | xargs -P $P -L1 bash -c 'n=$0; /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash '$R'/run.sh bash '$R'/run_sample.sh $n $1 $2 $3 $4 $5 4 mb > '$R'/samples/$n.out 2>&1'
echo queue finished > $R/samples/queue.done
