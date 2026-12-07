#!/bin/bash
# cluster -> local (results only; data and per-run npz stay on the cluster)
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kalman-gigafit-misunderstand-test
cd "$(dirname "$0")"; ssh $H "cd $R && tar cf - *.json *.png *.pdf *.md logs 2>/dev/null" | tar xf -
