#!/bin/bash
# local -> cluster (code only)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn
cd "$(dirname "$0")"; ssh $H "mkdir -p $R/logs"; scp -q *.py *.sh $H:$R/
