#!/bin/bash
C=lap284@lnx7188.classe.cornell.edu:/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/fixedpoint
rsync -a -e "ssh -o BatchMode=yes -o ControlPath=~/.ssh/cm/%h" --include='*.json' --include='*.txt' --include='*.md' --include='logs/' --include='logs/*' --exclude='out/*' --exclude='*.npz' --exclude='*.pkl' $C/ "$(dirname "$0")/"
