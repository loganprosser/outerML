"""port variants on disk tracks: ordering of the updates, alpha magnitude, tilted/approxB.  Usage: diag_var.py S LIMIT"""
import sys, pickle, copy
from pathlib import Path
import numpy as np
import common as K, fitlib as FL, kfimp as M
HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE.parent / "kf-holistic" / "modtab.pkl", "rb"))
S, lim = sys.argv[1], int(sys.argv[2])
J = pickle.load(open(G17 / f"jobs_{S}.pkl", "rb"))[:lim]
X_OUT, ST_R = 0.0114192, 1.0449e-6
def mod(G, kind):
    G = copy.deepcopy(G)
    if kind == "r": G = sorted(G, key=lambda g: g["r"])
    if kind == "z": G = sorted(G, key=lambda g: abs(g["z"]))
    if kind == "rev": G = G[::-1]
    if kind == "alpha0.5":
        for g in G: g["alpha"] *= 0.5
    if kind == "alpha2":
        for g in G: g["alpha"] *= 2
    if kind == "aneg":
        for g in G:
            if g["z"] < 0: g["alpha"] *= -1
    if kind == "apos":
        for g in G:
            if g["z"] > 0: g["alpha"] *= -1
    if kind == "a_ring":
        pass
    if kind.startswith("dl"):
        dl = float(kind[2:])
        for g in G:
            g["alpha"] += g["xs"] * dl * 0.009 / g["r"] ** 2
    if kind == "notilt":
        for g in G: g["tilted"] = False
    if kind == "alltilt_b":
        for g in G: g["tilted"] = g["barrel"] and g["ps"] and g["tilted"]
    if kind == "allps2S_b":
        for g in G: g["b"] = g["b"]
    return G
kinds = ["P"] + [f"dl{x}" for x in (-4,-3,-2,-1,-0.5,0.5,1,2,3,4)]
for c in (0, 1):
    out = {k: [] for k in kinds}; meta = []
    for j in J:
        if c not in j["off"] or len(j["off"][c]["stubs"]) < 3: continue
        St, o = j["off"][c]["stubs"], j["off"][c]
        Hr, Cr, Rr, si, ps = K.assemble(St, T, lorentz=True, bend=True)
        q = FL._w(Hr, Cr, FL.BS if c == 0 else None)[0].x[:5]
        G0 = M.stub_geo(St, T)
        nd = sum(1 for g in G0 if not g["barrel"]); n2 = sum(1 for g in G0 if (not g["barrel"]) and not g["ps"])
        meta.append((nd, n2))
        sd = (-q[0] / M.IPR, q[1], q[3], q[4], q[2])
        for k in kinds:
            P = M.official_kf(mod(G0, k), sd, 4 if c == 0 else 5)
            ri = (np.floor(M.IPR * abs(P[0]) / ST_R) + 0.5) * ST_R
            out[k].append(X_OUT / ri / o["pt"] - 1)
    meta = np.array(meta)
    print(f"\n=== c={c} {S} {len(meta)}: frac |dpt|>1% | disk tracks | disk tracks with 2S disk | disk tracks w/o 2S disk")
    for k, v in out.items():
        v = np.abs(np.array(v)); d = meta[:, 0] > 0
        print(f"{k:10s}: {np.mean(v[d] > .01):.3f} | {np.mean(v[meta[:,1] > 0] > .01):.3f} | {np.mean(v[d & (meta[:,1]==0)] > .01):.3f}   no-disk {np.mean(v[~d] > .01):.3f}")
