#!/bin/bash
# step 4: stack one characteristic at a time on the hold-out tracks (4850 displaced muon tracks), 8 workers (shared machine)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-hitmodel
for m in "$@"; do ./run.sh hls4ml/reco/reco-hitmodel/hmfit.py "$m" hold_disp 8; done
