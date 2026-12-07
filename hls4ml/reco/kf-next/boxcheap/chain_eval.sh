cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/boxcheap
export RI_PROCS=12
bash run.sh eval_bc.py g17 > logs/eval_g17.txt 2>&1
bash run.sh eval_bc.py pu > logs/eval_pu.txt 2>&1
touch out/eval.done
