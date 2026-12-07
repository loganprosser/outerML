#!/bin/bash
# local -> cluster (code only; retries, the link to lnx4555 drops now and then)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/upgrade
cd "$(dirname "$0")"
for i in 1 2 3 4 5; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=30 $H "mkdir -p $R/logs $R/data $R/runs $R/claims" && scp -q -o ConnectTimeout=30 *.py *.sh jobs.txt $H:$R/ && exit 0
  sleep 8
done
exit 1
