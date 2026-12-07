#!/bin/bash
# all dumps: prompt training (coll 0), wide-box d0 training (coll 1), gun17 test (both)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kalman-gigafit-misunderstand-test
export RI_PROCS=${RI_PROCS:-80}
bash run.sh dump.py data/g17_0.npz gun17 0 > logs/dump_g17_0.log 2>&1
bash run.sh dump.py data/g17_1.npz gun17 1 > logs/dump_g17_1.log 2>&1
bash run.sh dump.py data/tr_0.npz prep 0 ../kalman/kf-nn/data/trA.npz,../kalman/kf-nn/data/trB.npz > logs/dump_tr_0.log 2>&1
bash run.sh dump.py data/w_1.npz prep 1 ../kalman/kf-nn/data/wA.npz,../kalman/kf-nn/data/wB.npz > logs/dump_w_1.log 2>&1
touch data/dump_all.done
