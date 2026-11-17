"""Diagnostic for 'is the fit inefficient or is the model wrong': synthetic muons generated exactly from the L4 model (assumed hit errors, Highland kinks, pre-first-stub kink, beam line),
on the real stub geometry of real muons, fitted with the kf-holistic final G fit (common.gfit, pre = 0.08 at 8 cm, beam line) without LUT.  Error / Fisher sigma (lim_*.npz set L4) per pT bin.
usage: synth.py [N per bin] [meas]  -> synth.json (synth_meas.json with 'meas': noise = measured stub errors (limit.over_meas), fit weights = assumed errors, compared with L4m and Lmh)"""
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

import lib as L
import common as K
import fitlib as FL
import fits as FT

PTB = [(2, 5), (10, 30), (65, 100), (135, 1e9)]
MEAS = len(sys.argv) > 2 and sys.argv[2] == "meas"
SETN = "L4m" if MEAS else "L4"


def one(args):
    job, sig4, seed = args
    rng = np.random.default_rng(seed)
    q = L.true_q(job)
    St = job["off"][0]["stubs"]
    try:
        cfg = L.configs(St, q)[1]
        H, C, R, ds = cfg["H"], cfg["C"], cfg["R"], cfg["ds"]
        n = len(H)
        th, th0 = L.prior_widths(R, H, q, 1)
        kinks = rng.normal(size=(n - 1, 2)) * th[:, None]
        k0 = rng.normal(size=2) * th0
        X = K.traj_pre(q, ds, kinks, k0, L.SM)
        # the whiteners add a (5 um)^2 floor on the normal: draw with the same matrix
        if MEAS:
            import limit as LM
            Cn = L.hits_of(St, True, "exact", q, LM.over_meas)[1]
        else:
            Cn = C
        Cf = Cn + FT.EPS * np.eye(3)
        X = X + np.einsum("nij,nj->ni", np.linalg.cholesky(Cf), rng.normal(size=(n, 3)))
        # beam line: the fit's prior d = 0 +- 10 um is a measurement; truth d drawn from it
        qt = q.copy()
        qt[2] = rng.normal() * FL.BS
        X = K.traj_pre(qt, ds, kinks, k0, L.SM) + (X - K.traj_pre(q, ds, kinks, k0, L.SM))
        p = K.gfit(X, C, R, FL.BS, 1.0, L.PRE, L.SM)[0]
        t = FL.params(X, qt)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
        return None
    e = [1e4 * (p[3] - t[3]), 10 * (p[4] - t[4]), 1e3 * K.wrap(p[2] - t[2]), 100 * (abs(t[0]) / abs(p[0]) - 1), 1e4 * (p[1] - t[1])]
    return e, sig4


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    out = {}
    tasks, tag = [], []
    for name in "AB":
        jobs = pickle.load(open(L.G17 / f"jobs_{name}.pkl", "rb"))
        lm = np.load(L.HERE / f"lim_{name}.npz")
        s4 = lm["sig"][:, 0, list(lm["names"]).index(SETN)]
        for (lo, hi) in PTB:
            idx = [i for i, j in enumerate(jobs) if lo <= j["pt"] < hi and 0 in j["off"] and len(j["off"][0]["stubs"]) >= 4 and np.isfinite(s4[i]).all()][:N]
            tasks += [(jobs[i], s4[i], 1000 * i + len(tasks)) for i in idx]
            tag += [(lo, hi)] * len(idx)
    with Pool(min(int(os.environ.get("RI_PROCS", 24)), 24)) as p:
        res = p.map(one, tasks, chunksize=8)
    for (lo, hi) in PTB:
        r = [x for x, t in zip(res, tag) if x is not None and t == (lo, hi)]
        if not r:
            continue
        E = np.array([x[0] for x in r])
        S = np.array([x[1] for x in r])
        import report_limit as RL
        row = {}
        for k, pn in enumerate(("d0", "z0", "phi", "pt", "eta")):
            sg = S[:, RL.COL[pn]] * RL.SIGU[pn] if pn != "pt" else S[:, 3]
            lim = RL.mix1s(sg, pn)
            m = K.s68(E[:, k])
            row[pn] = dict(fit_s68=m, limit=lim, ratio=m / lim, median=float(np.median(E[:, k])), n=len(E))
        out[f"{lo}-{hi}"] = row
        print(lo, hi, {k: round(v["ratio"], 3) for k, v in row.items()}, "n", len(E), flush=True)
    json.dump(out, open(L.HERE / ("synth_meas.json" if MEAS else "synth.json"), "w"), indent=1)
