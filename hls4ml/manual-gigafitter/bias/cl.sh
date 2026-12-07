#!/bin/bash
# run a command in the cluster bias folder, retrying the ssh connection: bash cl.sh 'bash run.sh x.py'
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/bias
for i in 1 2 3 4; do ssh -n -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=15 $H "cd $R && $1" && exit 0; [ $? -ne 255 ] && exit 1; sleep 5; done
