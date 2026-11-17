#!/bin/bash
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-improve
cd "$(dirname "$0")"; ssh $H "cd $R && tar cf - *.md *.json logs 2>/dev/null" | tar xf -
