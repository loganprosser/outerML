#!/bin/bash
# kf-next/lowpt: copy the small result files (md, json, log) from the cluster
L=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/lowpt
cd "$(dirname "$0")" && ssh lap284@lnx4555.classe.cornell.edu "cd $L && tar cf - *.md *.json *.log" | tar xf -
