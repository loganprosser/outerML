"""bias study (b): does the energy-loss term remove the low-pT barrel bias?  SIM hits, plain / field fix / field fix + energy-loss term, tracks of train_disp copy 0 + hold_disp + test_disp (the three sets are disjoint tracks).
Per variant: median pT error [% of pT] = a + b / pT (|eta| < 0.6, weighted least squares over 6 pT bins), and the phi error x sign(c) = A |c| + B c^2 [mrad] (least squares on tracks, |eta| < 0.6, 1/pT > 0.07) -> eloss.json"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = HERE.parent
med = np.median
parts = []
for name, nmax in (("train_disp", 43658), ("hold_disp", None), ("test_disp", None)):
    d = np.load(M / "data" / f"{name}.npz")
    f = np.load(HERE / "data" / f"fix_{name}_sim.npz")
    k = nmax or len(d["pt"])
    parts.append((d["pt"][:k], d["eta"][:k], d["c_t"][:k], {v: f["e_" + v][:k] for v in ("plain", "fix", "fixE")}))
pt, eta, c = (np.concatenate([p[i] for p in parts]) for i in range(3))
E = {v: np.concatenate([p[3][v] for p in parts]) for v in ("plain", "fix", "fixE")}
out = {}
ib = [(1.9, 3), (3, 5), (5, 8), (8, 14), (14, 25), (25, 50)]
for v, e in E.items():
    bm = (eta < 0.6) & np.isfinite(e).all(1)
    xs, ys, ws = [], [], []
    for lo, hi in ib:
        q = bm & (pt >= lo) & (pt < hi)
        xs.append((1 / pt[q]).mean()); ys.append(med(e[q, 3])); ws.append(1 / (1.2533 * e[q, 3].std() / np.sqrt(q.sum())) ** 2)
    xs, ys, ws = map(np.array, (xs, ys, ws))
    A = np.stack([np.ones_like(xs), xs], 1)
    co = np.linalg.solve(A.T @ (A * ws[:, None]), A.T @ (ws * ys))
    se = np.sqrt(np.linalg.inv(A.T @ (A * ws[:, None]))[1, 1])
    q = bm & (1 / pt > 0.07)
    cc, ph, d0 = np.abs(c[q]), e[q, 2] * np.sign(c[q]), e[q, 0] * np.sign(c[q])
    A2 = np.stack([cc, cc ** 2], 1)
    out[v] = dict(n_barrel=int(bm.sum()), pt_err_a=float(co[0]), pt_err_b_pct_GeV=float(co[1]), pt_err_b_se=float(se), implied_dE_MeV=float(-10 * co[1]),
                  pt_median_err_by_bin=dict(zip([f"{lo}-{hi}" for lo, hi in ib], map(float, ys))),
                  phi_odd_A_B=[float(x) for x in np.linalg.lstsq(A2, ph, rcond=None)[0]], d0_odd_A_B=[float(x) for x in np.linalg.lstsq(A2, d0, rcond=None)[0]], n_phi=int(q.sum()),
                  phi_median_x_sign_c_pt_lt_7=float(med(ph[1 / pt[q] > 0.14])), d0_median_x_sign_c_pt_lt_7=float(med(d0[1 / pt[q] > 0.14])), n_pt_lt_7=int((1 / pt[q] > 0.14).sum()))
json.dump(out, open(HERE / "eloss.json", "w"), indent=1)
print(json.dumps(out, indent=1))
