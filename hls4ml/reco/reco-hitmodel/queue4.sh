#!/bin/bash
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-hitmodel
while pgrep -f "[q]ueue3.sh" > /dev/null; do sleep 20; done
./run.sh hls4ml/reco/reco-hitmodel/crlb.py stated cls+fpga cls
./run.sh hls4ml/reco/reco-hitmodel/finaleval.py final_all.json stated cls cls+fpga
mv ../final_all.json . 2>/dev/null; mv /nfs/cms/tracktrigger/logan/claude_autorun/outerML/final_all.json . 2>/dev/null
./run.sh hls4ml/reco/reco-hitmodel/export_features.py cls+fpga
