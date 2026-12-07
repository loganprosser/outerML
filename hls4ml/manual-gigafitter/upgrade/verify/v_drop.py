"""verifier: all-three mean prediction without the runs with >= 200 skipped steps (d0 s5, phi s3, pT s4), vs U3 and U2F (own bootstrap)."""
import sys
import numpy as np
sys.path.insert(0, "verify")
import v_nets as V
F, RF = np.load("fits.npz"), np.load("../recipe/recipe_fits.npz")
D = {n: dict(np.load(f"../data/{n}.npz")) for n in ("test_prompt", "test_disp")}
for t in V.PAR:
    ae = np.abs(D[V.SET[t]]["eta"]); pt = D[V.SET[t]]["pt"]
    for g, (lo, hi) in V.REG.items():
        for b in range(5):
            V._M[(t, g, b)] = (ae >= lo) & (ae < hi) & (pt >= V.PT[b]) & (pt < V.PT[b + 1])
drop = dict(d0=5, phi=3, pt=4)
E = {"U3": {t: F[f"{V.SET[t]}|U3|e"][:, i].astype(float) for i, t in enumerate(V.PAR)},
     "U2F": {t: RF[f"{V.SET[t]}|U2F|e"][:, i].astype(float) for i, t in enumerate(V.PAR)},
     "A3_4": {t: np.mean([np.load(f"runs/123_{t}_16x16_lr0.003_s{s}.npz")["test_e"].astype(float) for s in range(1, 6) if s != drop.get(t)], 0) for t in V.PAR}}
print({t: round(V.s68(E["A3_4"][t]), 4) for t in V.PAR})
V._E.update(E)
for j in (("A3_4", "U3"), ("A3_4", "U2F")):
    print(V.job(j))
