"""tuning on the training holdout: 1 sigma ratio to the Gaussian final fit per spec (z0, eta, pt, phi), pT groups"""
import sys, numpy as np
import report as HR
d = np.load(sys.argv[1], allow_pickle=True)
D = {k: d[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}
sp = list(d["specs"]); pt = d["pt"]
ok = np.isfinite(d["res0"]).all((1, 2))
print("muons", ok.sum(), "pT quantiles", np.percentile(pt[ok], [0, 25, 50, 75, 100]).round(1))
E0 = HR.errs(D, d["res0"][:, 0])
grp = ((2, 10), (10, 65), (65, 1e9), (2, 1e9))
print("spec | ratio to Gaussian (z0 / eta / pt / phi) for pT groups", grp)
for i in range(1, 1 + len(sp)):
    E1 = HR.errs(D, d["res0"][:, i]); line = []
    for lo, hi in grp:
        m = ok & (pt >= lo) & (pt < hi)
        line.append(" ".join(f"{HR.s68(E1[p][m]) / HR.s68(E0[p][m]):.3f}" for p in ("z0", "eta", "pt", "phi")))
    print(f"{sp[i-1]:28s} | " + " | ".join(line))
