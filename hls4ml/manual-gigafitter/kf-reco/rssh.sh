#!/bin/bash
# run a command in kf-reco on the cluster, retrying the ssh connection (the link drops now and then): bash rssh.sh 'bash run.sh script.py'
H=lap284@lnx4555.classe.cornell.edu; R=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/kf-reco
for i in 1 2 3 4 5 6; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 $H "cd $R && $1"; rc=$?
  [ $rc -ne 255 ] && exit $rc
  sleep 5
done
exit 255
