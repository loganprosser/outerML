"""quick look: reproduce kf-holistic final row and compare box specs (raw, no LUT) on the first N test muons. usage: ana_small.py out/xxx.npz"""
import sys, numpy as np
import report as HR
import common as K
d = np.load(sys.argv[1], allow_pickle=True)
n = len(d["evt"])
h = np.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-holistic/hol_A_final.npz")
rows = list(h["rows"]); fi = rows.index("P2 pre-kink 0.08 at 8cm")
ref = h["res"][:n, 0, fi]
ok = np.isfinite(ref).all(1) & np.isfinite(d["res0"][:, 0]).all(1)
print("reproduction: max |diff| per param (c,eta,phi,d0,z0):", np.abs(ref - d["res0"][:, 0])[ok].max(0), "muons", ok.sum())
D = {k: d[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}
sp = list(d["specs"])
pt = d["pt"]
for lo, hi in ((2, 10), (10, 100), (100, 1e9), (2, 1e9)):
    m = (pt >= lo) & (pt < hi) & ok
    print(f"--- pT {lo}-{hi} GeV  n={m.sum()}  (beam, all |eta|; 1 sigma: z0 mm, eta 1e-4, pt %, phi mrad)")
    for i in range(1 + len(sp)):
        P = d["res0"][:, i]; ok2 = m & np.isfinite(P).all(1)
        E = HR.errs(D, P)
        print(f"{'gauss' if i == 0 else sp[i-1]:70s}", *[f"{p} {HR.s68(E[p][ok2]):.4g}" for p in ("z0", "eta", "pt", "phi")], f"n={ok2.sum()}")
