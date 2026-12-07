#!/bin/bash
# cluster lnx4555 GPU 0 (L40): control test sets (kf-nn f_{gun17,pu}.npz rebuilt with the nnbox build_nn, rows = kf-nn's nn_*_c*.npz), then the nets, 5 calls at a time (kf-nn protocol: 200k steps, 3 lr x 3 seeds).
N=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/nnbox; KN=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn
cd $N; export CUDA_VISIBLE_DEVICES=0
while [ ! -f out/chain_feat.done ]; do sleep 30; done
for t in g17 pu; do kf=$t; [ $t = g17 ] && kf=gun17; for c in 0 1; do bash run.sh build_nn.py test nk_${t}_c$c.npz $KN/data/f_$kf.npz $c >> logs/build.txt 2>&1; done; done
tr() { # arm data size targets sets...
  local arm=$1 data=$2 H=$3 tg=$4 sub=$5; shift 5
  local c=0 p=nk; [ $sub = d0 ] && c=1; [ $arm = b1 ] && p=nb
  bash run.sh train_nn.py $data --hidden ${H/x/ } --targets $tg --sets "$@" --tests g17=${p}_g17_c$c.npz pu=${p}_pu_c$c.npz --out runs_${arm}_$sub > logs/train_${arm}_${sub}_$H.log 2>&1
}
tr ctrl nk_prompt 8x8 "z0 phi pt eta" beam c_cov_res & tr ctrl nk_prompt 16x16 "z0 phi pt eta" beam c_cov_res & tr ctrl nk_wide 8x8 d0 d0 c_cov_res & tr ctrl nk_wide 16x16 d0 d0 c_cov_res &
tr b1 nb_prompt 16x16 "z0 phi pt eta" beam c_cov_res c_ep &
wait
tr b1 nb_prompt 8x8 "z0 phi pt eta" beam c_cov_res c_ep & tr b1 nb_prompt 64x64 "z0 phi pt eta" beam c_cov_res c_ep & tr b1 nb_wide 8x8 d0 d0 c_cov_res c_ep & tr b1 nb_wide 16x16 d0 d0 c_cov_res c_ep & tr b1 nb_wide 64x64 d0 d0 c_cov_res c_ep &
wait
touch out/chain_train.done
