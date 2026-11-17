#!/bin/bash
# local -> cluster mirror (code only); pull results with pull.sh
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-improve
cd "$(dirname "$0")"; ssh $H "mkdir -p $R/logs"; scp -q *.py run.sh $H:$R/
