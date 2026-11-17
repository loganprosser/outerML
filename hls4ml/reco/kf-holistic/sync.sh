#!/bin/bash
# local -> mirror (code only)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-holistic
cd "$(dirname "$0")"; scp -q *.py run.sh $H:$R/
