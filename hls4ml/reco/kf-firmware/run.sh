#!/bin/bash
# usage: /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash run.sh <cmd...>  (cwd = this dir, CMSSW_17_0_0 env of gun17)
HERE="$(dirname "$(readlink -f "$0")")"
source /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/env.sh
cd "$HERE"
"$@"
