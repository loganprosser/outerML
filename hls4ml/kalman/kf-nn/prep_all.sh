#!/bin/bash
# cluster (any machine, no CMSSW): dump trees -> data/{trA,trB,dA,dB}.npz (kf-pileup/prep_pu.py, default chain: coll 0 prompt, 1 extended), 4 in parallel, then fit products (feat.py) -> data/f_{tr,d}.npz
K=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn; O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML; cd $K; mkdir -p data
for g in trA trB dA dB; do
  ( [ -f data/$g.done ] || { $O/../venv/bin/python $O/hls4ml/reco/kf-pileup/prep_pu.py $K/data/$g.npz $(ls $K/samples/${g}_s*_dump.root | paste -sd,) > logs/prep_$g.log 2>&1 && touch data/$g.done; } ) &
done
wait
export RI_PROCS=${RI_PROCS:-40}
bash run.sh run_feat.py prep $K/data/f_tr.npz $K/data/trA.npz,$K/data/trB.npz colls=0 genuine=1 > logs/feat_tr.log 2>&1
bash run.sh run_feat.py prep $K/data/f_d.npz $K/data/dA.npz,$K/data/dB.npz colls=1 genuine=1 > logs/feat_d.log 2>&1
echo done > data/prep_all.done
