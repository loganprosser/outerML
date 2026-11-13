#!/bin/bash
# training-row fits (for the LUT and for choosing options on 48k tracks) and the test fits
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-hitmodel
P=10
for m in cls stated; do
  for s in train_disp test_disp test_prompt; do ./run.sh hls4ml/reco/reco-hitmodel/hmfit.py $m $s $P; done
done
for m in cls+amb1.5 cls+cut1.5; do ./run.sh hls4ml/reco/reco-hitmodel/hmfit.py $m train_disp $P; done
