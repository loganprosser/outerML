#!/bin/bash
# local -> cluster (code only; retries, the link drops now and then)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/kf-reco
cd "$(dirname "$0")"
for i in 1 2 3 4 5; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=30 $H "mkdir -p $R/logs $R/out" && scp -q -o BatchMode=yes -o ConnectTimeout=30 *.py *.sh $H:$R/ && exit 0
  sleep 5
done
echo "sync failed" >&2; exit 1
