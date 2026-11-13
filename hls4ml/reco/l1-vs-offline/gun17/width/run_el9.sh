#!/bin/bash
# usage: bash run_el9.sh "<cmd>"  (on lnx4555) runs <cmd> inside cmssw-el9 with the scram area in gun17/width
D=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/width
exec /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -B /data2 -- /bin/bash -c "source /cvmfs/cms.cern.ch/cmsset_default.sh; cd $D; [ -d CMSSW_17_0_0 ] || scram p CMSSW_17_0_0 >/dev/null 2>&1; cd $D/CMSSW_17_0_0/src; eval \$(scram runtime -sh); cd $D; $1"
