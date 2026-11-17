#!/bin/bash
# inside cmssw-el9: own scram area kf-pileup/CMSSW_17_0_0 with the L1VPU dump plugin
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup
[ -d CMSSW_17_0_0 ] || scram p CMSSW_17_0_0
cd CMSSW_17_0_0/src && eval $(scram runtime -sh)
rm -rf L1VPU; cp -r ../../plugin/L1VPU .
scram b -j 6
