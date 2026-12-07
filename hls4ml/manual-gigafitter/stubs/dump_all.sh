#!/bin/bash
# all dumps: gun17 (prompt coll 0 = beam mode, extended coll 1 = free), training (trA+trB prompt, wA+wB wide vertex box), PU200 muons (loosely genuine, as kf-nn f_pu)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/stubs
O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML; N=$O/hls4ml/kalman/kf-nn/data; P=$O/hls4ml/reco/kf-pileup/data
export RI_PROCS=${RI_PROCS:-40}
bash run.sh dump_stubs.py data/g17_0.npz gun17 0 > logs/dump_g17_0.log 2>&1
bash run.sh dump_stubs.py data/g17_1.npz gun17 1 > logs/dump_g17_1.log 2>&1
bash run.sh dump_stubs.py data/pu_0.npz prep 0 $P/puA.npz,$P/puB.npz genuine=0 > logs/dump_pu_0.log 2>&1
bash run.sh dump_stubs.py data/pu_1.npz prep 1 $P/puA.npz,$P/puB.npz genuine=0 > logs/dump_pu_1.log 2>&1
bash run.sh dump_stubs.py data/tr_0.npz prep 0 $N/trA.npz,$N/trB.npz > logs/dump_tr_0.log 2>&1
bash run.sh dump_stubs.py data/w_1.npz prep 1 $N/wA.npz,$N/wB.npz > logs/dump_w_1.log 2>&1
touch data/dump_all.done
