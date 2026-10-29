#!/bin/sh
# Phase 2 batch on lnx4555: d0 on the L40 (cuda:0), z0 on the L4 (cuda:1), 16x16 and 64x64 side by side; logs in next-tests/logs.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-../venv/bin/python}
mkdir -p hls4ml/next-tests/logs
sets() { $PY -c "import sys; sys.path.insert(0, 'hls4ml/next-tests'); import features as f; print(' '.join(k for k in f.SETS if k.startswith('$1')))"; }
for job in "d0 cuda:0 16" "d0 cuda:0 64" "z0 cuda:1 16" "z0 cuda:1 64"; do
  set -- $job
  OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 nohup $PY hls4ml/next-tests/train_views.py --hidden $3 $3 --targets $1 --sets $(sets $1) \
    --device $2 --steps 300000 > hls4ml/next-tests/logs/$1_$3x$3.log 2>&1 &
done
wait
