#!/bin/bash
# local -> cluster (code only); pull.sh does the reverse for small results
C=lap284@lnx7188.classe.cornell.edu:/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/fixedpoint
ssh -n -o BatchMode=yes -o ControlPath=~/.ssh/cm/%h ${C%%:*} "mkdir -p ${C#*:}/out ${C#*:}/logs"
rsync -a -e "ssh -o BatchMode=yes -o ControlPath=~/.ssh/cm/%h" --include='*.py' --include='*.sh' --include='*.json' --include='*.txt' --exclude='*' "$(dirname "$0")/" $C/
