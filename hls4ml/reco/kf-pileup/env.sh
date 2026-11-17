#!/bin/bash
# sourced inside cmssw-el9; own scram area kf-pileup/CMSSW_17_0_0 (built by build.sh, contains the L1VPU dump plugin)
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup/CMSSW_17_0_0/src && eval $(scram runtime -sh)
