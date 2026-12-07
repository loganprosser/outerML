#!/bin/bash
# cluster -> local (json, md, logs only; per-track arrays stay on the cluster)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/recipe
cd "$(dirname "$0")"
for i in 1 2 3 4 5; do ssh -n -o BatchMode=yes -o ConnectTimeout=30 $H "cd $R && tar cf - *.json logs/*.log 2>/dev/null" | tar xf - && exit 0; sleep 8; done; exit 1
