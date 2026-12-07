#!/bin/bash
# local -> cluster (code only; retries, the link drops now and then)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/recipe
cd "$(dirname "$0")"
for i in 1 2 3 4 5; do tar cf - *.py *.sh | ssh -o BatchMode=yes -o ConnectTimeout=30 $H "mkdir -p $R/logs && cd $R && tar xf -" && exit 0; sleep 8; done; exit 1
