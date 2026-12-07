#!/bin/bash
# post-hoc diagnostic: B1 + net on b_kf and b_cov (16x16, beam), then eval_post on gun17 and PU200
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/nnbox; export CUDA_VISIBLE_DEVICES=0 RI_PROCS=14
bash run.sh train_nn.py nb_prompt --hidden 16 16 --targets z0 phi pt eta --sets b_kf b_cov --tests g17=nb_g17_c0.npz pu=nb_pu_c0.npz --out runs_b1post_beam > logs/train_b1post_beam_16x16.log 2>&1
bash run.sh eval_post.py g17 > logs/post_g17.txt 2>&1
bash run.sh eval_post.py pu > logs/post_pu.txt 2>&1
touch out/post.done
