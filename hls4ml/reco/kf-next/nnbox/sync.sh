#!/bin/bash
# local -> cluster (code only); pull.sh does the reverse for small results
C=lap284@lnx4555.classe.cornell.edu:/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/nnbox
ssh -n -o BatchMode=yes -o ConnectTimeout=30 ${C%%:*} "mkdir -p ${C#*:}/out ${C#*:}/logs ${C#*:}/data"
rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=30" --include='*.py' --include='*.sh' --include='declared_primary.json' --exclude='*' "$(dirname "$0")/" $C/
