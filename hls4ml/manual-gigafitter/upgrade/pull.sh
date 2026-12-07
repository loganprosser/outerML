#!/bin/bash
# cluster -> local (small results only: json, md, tex, pdf, logs; data, per-track arrays and per-run npz stay on the cluster)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/upgrade
cd "$(dirname "$0")"; ssh -n -o BatchMode=yes $H "cd $R && tar cf - *.json *.md *.pdf *.tex logs/*.log 2>/dev/null" | tar xf -
