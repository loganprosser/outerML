"""(ii) and (iii) with the half-strip grid snap (L1_SNAP=1, files *_snap), same table as diag_report.py"""
import json
import numpy as np
import evaluate as EV
import report as R
import diag_report as D  # prints its table too
out = {}
for nm, m in (("(ii) pseudo, grid-snapped", "half_snap"), ("(iii) 3/4-bit+window, grid-snapped", "keep_snap")):
    out[nm] = D.score(R.load(D.HERE / f"fits_test_disp_{m}.npz"), R.load(D.HERE / f"fits_train_disp_{m}.npz"))
print("---")
for nm, r in out.items():
    for g in R.GROUPS:
        print(f"{nm:40s}{g:>11s}" + "".join(f"{r[t][g]:10.4g}" for t in EV.TARGETS))
json.dump(out, open(D.HERE / "diag_report_snap.json", "w"), indent=1)
