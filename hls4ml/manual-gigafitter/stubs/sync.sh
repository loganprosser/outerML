#!/bin/bash
# local -> cluster (code only)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/stubs
cd "$(dirname "$0")"; ssh -n -o BatchMode=yes $H "mkdir -p $R/logs $R/data $R/runs $R/claims"; scp -q *.py *.sh jobs.txt $H:$R/ 2>/dev/null || scp -q *.py *.sh $H:$R/
