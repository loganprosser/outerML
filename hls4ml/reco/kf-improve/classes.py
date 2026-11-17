"""s68 of official / port / K rows by track class (stub content), beam mode, pT >= 30 GeV.  Usage: classes.py"""
import pickle, sys
from pathlib import Path
import numpy as np
import common as K
import report_imp as RI
import report as HR
FINAL = RI.FINAL
HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE.parent / "kf-holistic" / "modtab.pkl", "rb"))
SET = sys.argv[1]
D, rows = RI.load([SET])
cls = {}
for c in (0, 1):
    v = []
    for s in "AB":
        for j in pickle.load(open(G17 / f"jobs_{s}.pkl", "rb")):
            st = j["off"][c]["stubs"] if c in j["off"] else []
            n2 = sum(1 for d in st if (not T[d["detId"]]["barrel"]) and not T[d["detId"]]["ps"])
            nd = sum(1 for d in st if not T[d["detId"]]["barrel"])
            nt = sum(1 for d in st if T[d["detId"]]["barrel"] and abs(T[d["detId"]]["n"][2]) > 0.02)
            v.append(0 if nd == 0 and nt == 0 else (1 if nd == 0 else (2 if n2 == 0 else 3)))
    cls[c] = np.array(v)
names = {0: "barrel flat only", 1: "barrel with tilted, no disk", 2: "disks, PS only", 3: "with 2S disk stubs"}
for mode, c in (("beam", 0), ("free", 1)):
    S = np.isfinite(D[f"off{c}_pt"])
    E = {"official": HR.off_err(D, c)}
    for nm in [n for n in rows if n[0] in "KZXP" and n != FINAL and not n.startswith("P1")]:
        E[nm[:30]] = HR.errs(D, rows[nm][:, c])
    ok = S & np.all([np.isfinite(rows[nm][:, c]).all(1) for nm in rows], axis=0)
    for lo, hi in ((65, 1e9),):
        for k in range(4):
            m = ok & (cls[c] == k) & (D["pt"] >= lo) & (D["pt"] < hi)
            pars = ("d0", "z0", "phi", "pt", "eta") if c else ("z0", "phi", "pt", "eta")
            print(f"\n{mode} pT {lo}-{hi if hi<1e8 else 'inf'} GeV, class '{names[k]}' n={m.sum()}: s68 ratio to official")
            for p in pars:
                base = K.s68(E["official"][p][m])
                print(f"  {p:3s} official {base:9.4g} | " + " | ".join(f"{nm[:3]} {K.s68(E[nm][p][m]) / base:.3f}" for nm in E if nm != "official"))
