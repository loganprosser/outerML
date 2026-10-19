"""Table every z0d0_64x64 run (overall + per band) next to the reference baselines."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Same 12,126-track holdout. Zero/FastFit/256x128 computed from xgb_study/data.npz;
# HistGBM-direct from complete-review/EVIDENCE.md (d0 only).
BASELINES = [
    ("zero predictor", 8.93, 5.85, 0.0, 43_508, None),
    ("FastFit", 177.6, 23.7, 0.063, 630.3, 201.7),
    ("256x128 5-head (deployed)", 12.07, 5.4, 0.138, 776.9, 45.5),
    ("HistGBM direct d0 (review)", 8.33, None, 0.362, None, None),
]

f = lambda v, p: "-" if v is None else f"{v:.{p}f}"
print(f"{'model':34}{'d0 RMSE':>8}{'d0 med':>8}{'d0 r':>7}{'z0 RMSE':>9}{'z0 med':>8}"
      f"{'d0>100':>7}{'z0>2mm':>7}{'gated':>7}  barrel/trans/endcap d0 RMSE")
for name, d0, d0m, r, z0, z0m in BASELINES:
    print(f"{name:34}{f(d0,2):>8}{f(d0m,2):>8}{f(r,3):>7}{f(z0,0):>9}{f(z0m,1):>8}")
print()
for p in sorted(HERE.glob("results/*.json")):
    m = json.loads(p.read_text())
    o = m["overall"]
    bands = "/".join(f"{m[b]['d0_rmse']:.1f}" for b in ("barrel", "transition", "endcap"))
    print(f"{m['name']:34}{o['d0_rmse']:8.2f}{o['d0_med']:8.2f}{o['d0_r']:7.3f}{o['z0_rmse']:9.0f}"
          f"{o['z0_med']:8.1f}{o['d0_n_gt100um']:7}{o['z0_n_gt2mm']:7}{f(o.get('d0_rmse_gated'),2):>7}  {bands}")
