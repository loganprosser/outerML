for s in A B; do for a in HYBRID HYBRID_DISPLACED; do for l in 0 1; do
  L=$(awk '{print int($1)}' /proc/loadavg); [ $L -gt 180 ] && { echo high load; exit 1; }
  cmsRun ntuple_cfg.py sample=$s algo=$a loose=$l > nt_${s}_${a}_${l}.log 2>&1 || echo FAIL $s $a $l
done; done; done
python3 analyze.py
