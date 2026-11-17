#!/bin/bash
# cluster lnx4555 (GPU): datasets, then the nets: beam (z0 phi pt eta) on the prompt sample, d0 on the displaced-vertex sample, hidden 8x8 and 16x16, 200k steps (train.py protocol)
K=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn; cd $K
bash run.sh build_nn.py train nn_prompt data/f_tr.npz 0 10 > logs/build_prompt.log 2>&1
bash run.sh build_nn.py train nn_disp data/f_d.npz 1 10 > logs/build_disp.log 2>&1
for H in "8 8" "16 16"; do
  n=${H// /x}
  nohup bash run.sh train_nn.py nn_prompt --hidden $H --targets z0 phi pt eta --tests g17=nn_g17_c0.npz pu=nn_pu_c0.npz --out runs_beam > logs/train_beam_$n.log 2>&1 &
  nohup bash run.sh train_nn.py nn_disp --hidden $H --targets d0 --tests g17=nn_g17_c1.npz pu=nn_pu_c1.npz --out runs_d0 > logs/train_d0_$n.log 2>&1 &
done
wait
echo done > logs/train_all.done
