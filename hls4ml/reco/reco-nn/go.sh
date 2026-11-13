#!/bin/bash
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-nn
for s in test_disp test_prompt hold_disp; do ./run.sh hls4ml/reco/reco-nn/fitfeat.py $s all 16; done
./run.sh hls4ml/reco/reco-nn/fitfeat.py train_disp 300000 16
