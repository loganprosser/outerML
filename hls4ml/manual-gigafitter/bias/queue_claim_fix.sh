#!/bin/bash
# one worker on GPU $1 for jobs_fixed.txt (claim = mkdir claims/NAME): lines = cfg target hidden seed lr name mode;  setsid nohup bash queue_claim_fix.sh 0 > logs/q.log 2>&1 < /dev/null &
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/bias
mkdir -p claims runs
while read -r cfg t h s lr name mode; do
  [ -z "$name" ] && continue
  mkdir claims/$name 2>/dev/null || continue
  [ -f runs/$name.json ] && continue
  [ "$cfg" = 0 ] && cfg=""
  FIXMODE=$mode CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash run.sh gf_fixed.py ../data --cfg "$cfg" --target $t --hidden ${h//x/ } --seed $s --lr $lr --out runs/$name > logs/$name.log 2>&1
done < ${JOBS:-jobs_fixed.txt}
