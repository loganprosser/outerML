#!/bin/bash
C=lap284@lnx4555.classe.cornell.edu:/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/nnbox
rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=30" --include='*.json' --include='*.md' --include='logs/' --include='logs/*' --exclude='*' $C/ "$(dirname "$0")/"
