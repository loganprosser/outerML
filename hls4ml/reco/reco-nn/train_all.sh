#!/bin/bash
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-nn
for h in "8 8" "16 16" "32 32" "256 128"; do ./run.sh hls4ml/reco/reco-nn/train_nn.py --hidden $h --steps 40000 2>&1 | grep -v -i warn; done
