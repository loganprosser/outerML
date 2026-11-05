"""Follow-up for low-pT tracks (ttbar), on each track's R2 chosen hits (fitlib.choose, then fitlib.robust's hit removal):
  W, G       : the hit-error-weighted fit, and reco-study's G with a scattering kink after every hit (fitlib.gfit, ph2_radL)
  + beam k   : the beam line as one more measurement, d0 = 0 with width sqrt(BS^2 + (k / pT)^2): the beam spot plus multiple
               scattering before the first outer-tracker layer, which no outer-tracker hit sees (pT from the W fit, k in um GeV);
               always, or only where it raises chi2 by less than CUT_BEAM ("if it fits")
  ... z0, eta from G : d0, phi, pT from the beam variant, z0 and eta from G (the beam line pulls the endcap fits along the coarse
               strip direction)
  + ttbar LUT: evaluate.py's table, trained on the ttbar tracks of even-numbered pp interactions (sim_event), applied to the odd ones
k and the variant are chosen on the even interactions; scores on the odd ones; the muon test tracks show the effect at high pT.
Writes scan_{test_prompt,test_disp,tt}.npz (per track: params 5, offsets 5, chi2) and scan.json (scores as evaluate.py).

Run on lnx4555 from outerML (environment as run.sh):  ../venv/bin/python hls4ml/reco/reco-improve/beam_scan.py
"""
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import evaluate as A
import fitlib as FL
import fits as FT
import run_fits as R

HERE = Path(__file__).resolve().parent
K_MS = (0, 200, 400, 800, 1600)  # um GeV
V = ["W", "G"] + [f"{f} + beam k={k}" for f in ("W", "G") for k in K_MS]


def one(args):
    job, radl = args
    P, Cv, _, _, Rl, _, ff = R.prepare(job, radl)
    sel = FL.choose(P, Cv)
    H, C, rl = (np.array([x[j] for x, j in zip(L, sel)]) for L in (P, Cv, Rl))
    o = np.argsort(np.linalg.norm(H, axis=1))
    H, C, rl = H[o], C[o], rl[o]
    out = np.full((len(V), 11), np.nan)
    put = lambda v, p, chi: out.__setitem__(V.index(v), np.r_[p, FT.offsets(p, ff), chi])
    try:
        r = FL.robust(H, C)
        keep = np.arange(len(H)) != r[4]
        H, C, rl = H[keep], C[keep], np.nan_to_num(rl[keep], nan=0.04)
        put("W", r[0], r[1])
        put("G", *FL.gfit(H, C, rl))
        pt = 1 / abs(r[0][0])  # c = q / pT
        for k in K_MS:
            bs = np.hypot(FL.BS, k * 1e-4 / pt)
            b = FL.wfit(H, C, bs)
            put(f"W + beam k={k}", b[0], b[1])
            put(f"G + beam k={k}", *FL.gfit(H, C, rl, bs))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out


def derived(out):
    """V + the 'if it fits' selections + the combinations with z0, eta from G"""
    names, cols = list(V), [out[:, i] for i in range(len(V))]
    g = out[:, V.index("G")]

    def mixed(x):
        m = x.copy()
        m[:, [1, 4, 6, 9]] = g[:, [1, 4, 6, 9]]  # params eta, z0; offsets z0, eta
        return m
    for f in ("W", "G"):
        base = out[:, V.index(f)]
        for k in K_MS:
            b = out[:, V.index(f"{f} + beam k={k}")]
            sel = np.where((b[:, 10] - base[:, 10] < A.CUT_BEAM)[:, None], b, base)
            for lab, x in ((f"{f} + beam k={k} if it fits", sel), (f"{f} + beam k={k} if it fits, z0 eta from G", mixed(sel)),
                           (f"{f} + beam k={k}, z0 eta from G", mixed(b))):
                names.append(lab)
                cols.append(x)
    return dict(V=names, out=np.stack(cols, 1))


def fit_all(jobs, radl, name):
    with Pool(int(os.environ.get("RI_PROCS", 96))) as pool:
        out = np.array(pool.map(one, list(zip(jobs, radl)), chunksize=16))
    np.savez_compressed(HERE / f"scan_{name}.npz", out=out, variants=V)
    print(f"{name}: {len(out):,} tracks, failed {int(np.isnan(out[:, :, 0]).any(1).sum())}", flush=True)
    return derived(out)


def main():
    res = {}
    for name, (jobs, sel, radl) in R.mu_jobs(("test_prompt", "test_disp")).items():
        f = fit_all(jobs, radl, name)
        d = dict(np.load(A.FC / "data_reco" / f"{name}.npz"))
        E = A.mu_errors(f, d)
        reg = A.regions(d["eta"], d["pt"])
        res[name] = {v: {t: A.scores(e[t], reg) for t in A.TARGETS} for v, e in E.items()}
    jobs, rows, radl = R.tt_jobs()
    f = fit_all(jobs, radl, "tt")
    Ht = dict(np.load(HERE / "hits_tt.npz"))
    truth, pt, ev = Ht["truth"][rows], Ht["pt"][rows], Ht["event"][rows]
    even = ev % 2 == 0
    E = A.tt_errors(f, truth)
    for v in list(E):  # tables from the even interactions
        E[f"{v} + ttbar LUT"] = {t: A.corrected(E[v][t], A.lut(np.where(even, E[v][t], np.nan), f["out"][:, f["V"].index(v), :5],
                                                                f["out"][:, f["V"].index(v), :5]), t) for t in A.TARGETS}
    base = A.regions(np.abs(truth[:, 1]), pt) | {"prompt (|d0| < 100 um)": np.abs(truth[:, 3]) < 0.01}
    reg = {f"{h} {k}": g & m for h, m in (("even", even), ("odd", ~even)) for k, g in base.items()}
    res["tt"] = {v: {t: A.scores(e[t], reg) for t in A.TARGETS} for v, e in E.items()}
    (HERE / "scan.json").write_text(json.dumps(res, indent=1))
    for t in A.TARGETS:
        print(f"tt odd {t:4s}: " + " | ".join(f"{v} {res['tt'][v][t]['odd all']:.3g}" for v in res["tt"] if "LUT" not in v), flush=True)


if __name__ == "__main__":
    main()
