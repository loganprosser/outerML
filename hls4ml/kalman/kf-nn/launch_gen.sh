#!/bin/bash
# cluster, outside the container: bash launch_gen.sh [PARALLEL=80]   queue of all shards (1 thread each), resumable.
# trA/trB: prompt training+holdout (2-30, 30-200 GeV, 80 shards x 250 events each, 10 muons/event); dA/dB: displaced-vertex d0 training sample (20 x 250 each)
K=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn; P=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup
N=${1:-80}
mkdir -p $K/samples; cd $K/samples
{ for k in $(seq 0 79); do echo "trA_s$k 2 30 250 $((1000+k)) 0"; echo "trB_s$k 30 200 250 $((2000+k)) 0"; if [ $k -lt 20 ]; then echo "dA_s$k 2 30 250 $((3000+k)) 1"; echo "dB_s$k 30 200 250 $((4000+k)) 1"; fi; done; } > $K/samples/queue.txt
cat $K/samples/queue.txt | xargs -P $N -L1 bash -c 'n=$0; /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash '$P'/run.sh bash '$K'/run_sample_nn.sh $n $1 $2 $3 $4 1 $5 > '$K'/samples/$n.out 2>&1'
echo queue finished > $K/samples/queue.done
