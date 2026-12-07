#!/bin/bash
# local -> cluster (code only; tar over ssh, retries the connection)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/bias
cd "$(dirname "$0")"
for i in 1 2 3 4 5; do tar cf - *.py *.sh | ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=15 $H "mkdir -p $R/data $R/plots $R/logs && cd $R && tar xf -" && exit 0; sleep 5; done; exit 1
