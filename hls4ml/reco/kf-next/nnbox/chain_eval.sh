#!/bin/bash
# cluster: after all nets: gun17 once, then PU200 once (RI_PROCS=14)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/nnbox; export RI_PROCS=14
while [ ! -f out/chain_train.done ]; do sleep 30; done
bash run.sh eval_nb.py g17 400 7,8 > logs/eval_g17.txt 2>&1
bash run.sh eval_nb.py pu 400 7,8 > logs/eval_pu.txt 2>&1
touch out/eval.done
