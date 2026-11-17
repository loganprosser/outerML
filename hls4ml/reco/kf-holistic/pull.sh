#!/bin/bash
# cluster -> local: results (md/json/log), not the npz
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-holistic
cd "$(dirname "$0")"; ssh $H "cd $R && tar cf - *.md *.json logs 2>/dev/null" | tar xf -
