#!/bin/bash
# one worker on GPU $1: runs every line of jobs.txt that no other worker has claimed (claim = mkdir claims/NAME, atomic on the shared file system).
# line = cfg target hidden seed lr name; every run trains the nets on the U2 fit (gfu.py --variant U2, 8000 steps, batch 2048 = gf.py's defaults)
#   setsid nohup bash queue_claim.sh 0 > logs/q.log 2>&1 < /dev/null &      (test without GPU: JOBS=x.txt DEVICE=cpu EXTRA="--steps 4 --limit 30000" bash queue_claim.sh 0)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/upgrade
mkdir -p claims runs logs
while read -r cfg t h s lr name; do
  [ -z "$name" ] && continue
  mkdir claims/$name 2>/dev/null || continue
  [ -f runs/$name.json ] && continue
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash run.sh gfu.py data --variant U2 --device ${DEVICE:-cuda} $EXTRA --cfg "$cfg" --target $t --hidden ${h//x/ } --seed $s --lr $lr --out runs/$name > logs/$name.log 2>&1
done < ${JOBS:-jobs.txt}
