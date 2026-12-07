#!/bin/bash
# cluster: final runs, strictly one run at a time (RI_PROCS=12 workers -> never more than 16 processes of ours).  Part A (run_bc.py) hold/trainb were run first (same code), then this chain.
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/boxcheap
export RI_PROCS=12
for a in "run_bk.py hold fin 6000" "run_bk.py trainb fin 40000" "run_bc.py trainf fin 40000" "run_bk.py trainf fin 40000" \
         "run_bc.py test fin" "run_bk.py test fin" "run_bc.py pu fin" "run_bk.py pu fin"; do
  bash run.sh $a > logs/fin_${a// /_}.txt 2>&1
done
touch out/chain_fin.done
