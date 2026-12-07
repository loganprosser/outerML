#!/bin/bash
# one worker on GPU $1: runs every line of jobs_all.txt that no other worker has claimed (claim = mkdir claims/NAME, atomic on the shared file system, so lnx4555 and lnx7188 share the list).
#   setsid nohup bash queue.sh 0 > logs/q.log 2>&1 < /dev/null &        on lnx7188: PY=/nfs/cms/tracktrigger/logan/claude_autorun/venv_v100/bin/python (V100 needs a cu126 torch)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kalman-gigafit-misunderstand-test
mkdir -p claims
while read -r cfg t h s lr name; do
  [ -z "$name" ] && continue
  mkdir claims/$name 2>/dev/null || continue
  [ -f runs/$name.json ] && continue
  [ "$t" = d0 ] && D="data/w_1.npz data/g17_1.npz" || D="data/tr_0.npz data/g17_0.npz"
  [ "$cfg" = 0 ] && cfg=""
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash run.sh gf.py $D --cfg "$cfg" --target $t --hidden ${h//x/ } --seed $s --lr $lr --out runs/$name > logs/$name.log 2>&1
done < jobs_all.txt
