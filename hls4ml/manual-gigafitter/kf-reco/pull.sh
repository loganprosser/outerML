#!/bin/bash
# cluster -> local (json, md, logs; per-track npz stay on the cluster in out/)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/kf-reco
cd "$(dirname "$0")"; ssh -n -o BatchMode=yes $H "cd $R && tar cf - *.json *.md logs 2>/dev/null" | tar xf -
