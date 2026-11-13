#!/bin/bash
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-hitmodel
while pgrep -f "[q]ueue2.sh" > /dev/null; do sleep 20; done
for m in stated cls+fpga; do ./run.sh hls4ml/reco/reco-hitmodel/hmfit_tt.py $m 12; done
