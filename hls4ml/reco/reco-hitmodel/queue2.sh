#!/bin/bash
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-hitmodel
while pgrep -f "[q]ueue1.sh" > /dev/null; do sleep 20; done
P=10
./run.sh hls4ml/reco/reco-hitmodel/hmfit.py cls+lowonly test_disp $P
for s in train_disp test_disp test_prompt; do ./run.sh hls4ml/reco/reco-hitmodel/hmfit.py cls+fpga $s $P; done
