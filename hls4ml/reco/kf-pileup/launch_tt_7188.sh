#!/bin/bash
# on lnx7188: ttbar shards tt_s0-9 (4 threads each, 10 parallel = 40 threads <= 48). Same tree/markers as lnx4555.
R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup
cd $R/samples
grep '^tt_' queue.txt | xargs -P 10 -L1 bash -c 'n=$0; /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash '$R'/run.sh bash '$R'/run_sample.sh $n $1 $2 $3 $4 $5 4 mb > '$R'/samples/$n.out 2>&1'
echo done > $R/samples/queue_7188.done
