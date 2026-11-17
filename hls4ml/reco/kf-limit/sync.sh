#!/bin/bash
# local -> cluster (code), cluster -> local (results) : sync.sh push | pull
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-limit
cd "$(dirname "$0")"
if [ "$1" = push ]; then ssh $H "mkdir -p $R"; scp -q *.py run.sh $H:$R/; else ssh $H "cd $R && tar cf - *.md *.json *.png logs 2>/dev/null" | tar xf -; fi
