"""where does the port disagree with the official KF?  mismatch (|pt diff| > 1 % after quantisation) vs region, pT, nstub, stub types.  Usage: diag_port.py TAG LIMIT"""
import sys, pickle
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE.parent / "kf-holistic" / "modtab.pkl", "rb"))
tag, lim, S = sys.argv[1], int(sys.argv[2]), sys.argv[3]
IPR_H, X_OUT, ST_R = 3.8112 * 2.99792458e10 / 1e13, 0.0114192, 1.0449e-6
J = pickle.load(open(G17 / f"jobs_{S}.pkl", "rb"))[:lim]
f = np.load(HERE / f"imp_{S}_{tag}.npz")
for c in (0, 1):
    P = f["port"][:, c, 0]
    ri = (np.floor(IPR_H * np.abs(P[:, 0]) / ST_R) + 0.5) * ST_R
    pt_m = X_OUT / ri
    pt_o = f[f"off{c}_pt"]
    ok = np.isfinite(pt_m) & np.isfinite(pt_o)
    rel = np.abs(pt_m / pt_o - 1)
    bad = ok & (rel > 0.01)
    nd = np.array([sum(1 for d in j["off"][c]["stubs"] if not T[d["detId"]]["barrel"]) if c in j["off"] else -1 for j in J])
    n2sd = np.array([sum(1 for d in j["off"][c]["stubs"] if (not T[d["detId"]]["barrel"]) and not T[d["detId"]]["ps"]) if c in j["off"] else -1 for j in J])
    ntilt = np.array([sum(1 for d in j["off"][c]["stubs"] if T[d["detId"]]["barrel"] and abs(T[d["detId"]]["n"][2]) > 0.02) if c in j["off"] else -1 for j in J])
    print(f"\n=== c={c}: {ok.sum()} muons, mismatch(>1% pt): {bad.sum()} ({bad.sum()/ok.sum():.3f})")
    for nm, key in (("n stubs", f["nst"][:, c]), ("n disk stubs", nd), ("n 2S disk stubs", n2sd), ("n tilted stubs", ntilt)):
        print(nm, {int(v): f"{bad[ok & (key == v)].mean():.3f} (n={int((ok & (key == v)).sum())})" for v in np.unique(key[ok])})
    pt = f["pt"]
    for lo, hi in ((2, 5), (5, 10), (10, 30), (30, 65), (65, 135), (135, 300)):
        m = ok & (pt >= lo) & (pt < hi)
        if m.sum() < 5:
            continue
        print(f"pT {lo}-{hi}: mismatch {bad[m].mean():.3f}  median rel {np.median(rel[m]):.2e}  90% rel {np.percentile(rel[m], 90):.2e}  (n={int(m.sum())})")
    # phi systematic by charge
    d = (P[:, 1] - f[f"off{c}_phi"] + np.pi) % (2 * np.pi) - np.pi
    for q in (-1, 1):
        m = ok & (f["q"] == q)
        print("phi diff [mrad] charge", q, "median", np.median(d[m]) * 1e3, "by pT:", [round(float(np.median(d[m & (pt >= lo) & (pt < hi)]) * 1e3), 4) for lo, hi in ((2, 10), (10, 30), (30, 100), (100, 300)) if (m & (pt >= lo) & (pt < hi)).sum() > 3])
