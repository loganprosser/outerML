#!/bin/bash
# cluster -> local (results only; data and per-run npz stay on the cluster)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/stubs
cd "$(dirname "$0")"; ssh -n -o BatchMode=yes $H "cd $R && tar cf - *.json *.md logs 2>/dev/null" | tar xf -
