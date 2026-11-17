#!/bin/bash
# cluster: bash launch_wide.sh [PARALLEL=80]  wide displaced-vertex d0 sample: wA/wB 40 shards x 250 events each (2-30 / 30-200 GeV, box +-1.4 cm, seeds 5000+k / 6000+k), same chain as launch_gen.sh
K=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn; P=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup
N=${1:-80}
cd $K/samples
{ for k in $(seq 0 39); do echo "wA_s$k 2 30 250 $((5000+k)) 2"; echo "wB_s$k 30 200 250 $((6000+k)) 2"; done; } > $K/samples/queue_wide.txt
cat $K/samples/queue_wide.txt | xargs -P $N -L1 bash -c 'n=$0; /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash '$P'/run.sh bash '$K'/run_sample_nn.sh $n $1 $2 $3 $4 1 $5 > '$K'/samples/$n.out 2>&1'
echo queue finished > $K/samples/queue_wide.done
