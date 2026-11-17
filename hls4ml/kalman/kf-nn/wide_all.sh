#!/bin/bash
# cluster lnx4555: after launch_wide.sh: dumps -> data/{wA,wB}.npz -> fit products (extended collection) -> nn_wide_{train,hold}.npz -> d0 nets (8x8, 16x16) -> runs_d0w -> evaluate (d0 from the wide sample) -> ablation, report tables
K=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn; O=/nfs/cms/tracktrigger/logan/claude_autorun/outerML; cd $K
while [ ! -f samples/queue_wide.done ]; do sleep 20; done
for g in wA wB; do
  ( $O/../venv/bin/python $O/hls4ml/reco/kf-pileup/prep_pu.py $K/data/$g.npz $(ls $K/samples/${g}_s*_dump.root | paste -sd,) > logs/prep_$g.log 2>&1 ) &
done
wait
RI_PROCS=60 bash run.sh run_feat.py prep $K/data/f_w.npz $K/data/wA.npz,$K/data/wB.npz colls=1 genuine=1 > logs/feat_w.log 2>&1
bash run.sh build_nn.py train nn_wide data/f_w.npz 1 10 > logs/build_wide.log 2>&1
for H in "8 8" "16 16"; do
  n=${H// /x}
  nohup bash run.sh train_nn.py nn_wide --hidden $H --targets d0 --tests g17=nn_g17_c1.npz pu=nn_pu_c1.npz --out runs_d0w > logs/train_d0w_$n.log 2>&1 &
done
wait
export KFNN_D0=runs_d0w KFNN_TRD=nn_wide_train.npz RI_PROCS=60
bash run.sh evaluate.py g17 res_g17.json 400 > logs/eval_g17w.log 2>&1
bash run.sh evaluate.py pu res_pu.json 400 > logs/eval_puw.log 2>&1
bash run.sh ablation_d0.py > logs/ablation_d0.log 2>&1
bash run.sh sample_stats.py > /dev/null 2>&1
python3 sample_stats.py > /dev/null 2>&1
bash run.sh make_report.py res > logs/make_report.log 2>&1
echo done > logs/wide_all.done
