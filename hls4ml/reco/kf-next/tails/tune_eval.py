"""1 sigma per true-pT bin (all |eta|) of each row of a trn_{SET}_{MODE}.npz (tails.py train), no LUT; usage: tune_eval.py FILE"""
import sys
import numpy as np
import report as HR
r = np.load(sys.argv[1])
res, rows = r["res"], list(r["rows"])
c = 0 if "beam" in sys.argv[1] else 1
D = {k: r[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}
pars = ("pt", "phi", "z0", "eta") if c == 0 else ("d0", "pt")
bins = list(zip(HR.PT[:-1], HR.PT[1:]))
ok = np.isfinite(res[:, c, :, 0]).all(1)
print("muons", ok.sum(), "per bin", [int((ok & (D["pt"] >= a) & (D["pt"] < b)).sum()) for a, b in bins])
for p in pars:
    print("\n", p, "1 sigma per pT bin", HR.BINS)
    for i, n in enumerate(rows):
        e = HR.errs(D, res[:, c, i])[p]
        print(f"{n:16s}", " ".join(f"{HR.s68(e[ok & (D['pt'] >= a) & (D['pt'] < b)]):8.4g}" for a, b in bins))
print("\nmean LM evals", dict(zip(rows, r["nf"][:, c].mean(0).round(1))))
