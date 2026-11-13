#!/bin/bash
# run inside: cmssw-el9 -B /nfs -- bash env.sh <cmd>
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17
[ -d CMSSW_17_0_0 ] || scram p CMSSW_17_0_0
cd CMSSW_17_0_0/src && eval $(scram runtime -sh) && cd ../..
