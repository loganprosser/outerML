#!/bin/bash
# cluster: B1 fit products on every muon of kf-nn's samples (same job order as kf-nn's f_*.npz), merge with kf-nn's K4c files (same muons), net datasets. One run at a time, RI_PROCS=14.
N=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/nnbox; KN=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn; PU=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup/data
cd $N; export RI_PROCS=14
bash run.sh b1feat.py gun17 data/b1_g17.npz colls=0,1 > logs/b1_g17.txt 2>&1
bash run.sh b1feat.py prep data/b1_pu.npz $PU/puA.npz,$PU/puB.npz colls=0,1 genuine=0 > logs/b1_pu.txt 2>&1
bash run.sh b1feat.py prep data/b1_tr.npz $KN/data/trA.npz,$KN/data/trB.npz colls=0 genuine=1 > logs/b1_tr.txt 2>&1
bash run.sh b1feat.py prep data/b1_w.npz $KN/data/wA.npz,$KN/data/wB.npz colls=1 genuine=1 > logs/b1_w.txt 2>&1
for a in "g17 0,1" "pu 0,1" "tr 0" "w 1"; do set -- $a; f=$1; [ $f = g17 ] && kf=gun17 || kf=$f
  bash run.sh merge.py $KN/data/f_$kf.npz data/b1_$f.npz $f $2 > logs/merge_$f.txt 2>&1; done
bash run.sh build_nn.py train nk_prompt data/fk_tr.npz 0 10 > logs/build.txt 2>&1
bash run.sh build_nn.py train nb_prompt data/fb_tr.npz 0 10 >> logs/build.txt 2>&1
bash run.sh build_nn.py train nk_wide data/fk_w.npz 1 10 >> logs/build.txt 2>&1
bash run.sh build_nn.py train nb_wide data/fb_w.npz 1 10 >> logs/build.txt 2>&1
for t in g17 pu; do for c in 0 1; do bash run.sh build_nn.py test nb_${t}_c$c.npz data/fb_$t.npz $c >> logs/build.txt 2>&1; done; done
touch out/chain_feat.done
