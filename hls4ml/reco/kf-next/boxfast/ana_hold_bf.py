"""tuning on the training holdout: 1 sigma ratio to the Gaussian final fit (row 0, same muons) per boxfast row; z0, eta, pt, phi, pT groups.  usage: ana_hold_bf.py out/bf_hold_X.npz"""
import sys, json, numpy as np
import report as HR
d = np.load(sys.argv[1], allow_pickle=True)
D = {k: d[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}
sp = [json.loads(s) for s in d["specs"]]; pt = d["pt"]
ok = np.isfinite(d["res0"]).all((1, 2))
print("muons", ok.sum())
E0 = HR.errs(D, d["res0"][:, 0])
grp = ((2, 10), (10, 65), (65, 1e9), (2, 1e9))
print("row | ratio to Gaussian (z0 / eta / pt / phi) for pT groups", grp)
i = 1
for s in sp:
    for it in range(1, s["nit"] + 1):
        E1 = HR.errs(D, d["res0"][:, i]); line = []
        for lo, hi in grp:
            m = ok & (pt >= lo) & (pt < hi)
            line.append(" ".join(f"{HR.s68(E1[p][m]) / HR.s68(E0[p][m]):.3f}" for p in ("z0", "eta", "pt", "phi")))
        nm = f"{s['sel']}/{s['mode']}/{s['cav']}/{s.get('lut')}/w{s.get('w',1)}/it{it}"
        print(f"{nm:34s} | " + " | ".join(line)); i += 1
