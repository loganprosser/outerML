"""sensitivity of the port to the (unknown) tracklet seed: scale the seed q/pT by f and compare to the official pt.  Usage: diag_seed.py S LIMIT"""
import sys, pickle
from pathlib import Path
import numpy as np
import common as K, fitlib as FL, kfimp as M
HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE.parent / "kf-holistic" / "modtab.pkl", "rb"))
S, lim = sys.argv[1], int(sys.argv[2])
J = pickle.load(open(G17 / f"jobs_{S}.pkl", "rb"))[:lim]
IPR_H, X_OUT, ST_R = M.IPR, 0.0114192, 1.0449e-6
for c in (0, 1):
    rows = {f: [] for f in (0.8, 0.9, 1.0, 1.1, 1.25)}
    meta = []
    for j in J:
        if c not in j["off"] or len(j["off"][c]["stubs"]) < 3:
            continue
        St, o = j["off"][c]["stubs"], j["off"][c]
        Hr, Cr, Rr, si, ps = K.assemble(St, T, lorentz=True, bend=True)
        q = FL._w(Hr, Cr, FL.BS if c == 0 else None)[0].x[:5]
        G = M.stub_geo(St, T)
        nd = sum(1 for g in G if not g["barrel"])
        meta.append((nd, o["pt"], len(St)))
        for f in rows:
            sd = (-q[0] / M.IPR * f, q[1], q[3], q[4], q[2])
            P = M.official_kf(G, sd, 4 if c == 0 else 5)
            ri = (np.floor(IPR_H * abs(P[0]) / ST_R) + 0.5) * ST_R
            rows[f].append(X_OUT / ri / o["pt"] - 1)
    meta = np.array(meta)
    print(f"\n=== c={c} {S} {len(meta)} muons: fraction |pt port/official - 1| > 1 % (no disk stubs | with disk stubs) and median |rel|")
    for f, v in rows.items():
        v = np.abs(np.array(v))
        nod, dk = meta[:, 0] == 0, meta[:, 0] > 0
        print(f"seed x{f}: {np.mean(v[nod] > 0.01):.3f} | {np.mean(v[dk] > 0.01):.3f}   median {np.median(v[nod]):.2e} | {np.median(v[dk]):.2e}")
