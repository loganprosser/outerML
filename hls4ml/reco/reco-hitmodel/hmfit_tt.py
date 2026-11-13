"""ttbar PU200 with the hit-error model: the G fit (W + a scattering kink after every hit, Highland prior from ph2_radL) on the chi2-chosen clusters after
R2's hit removal, as reco-improve/beam_scan.py (variants W, G), with the muon-trained class errors.  Scores on the odd-numbered pp interactions, ttbar LUT
(median error per charge x |eta| x |c| octile) from the even ones, as reco-improve.
usage (run.sh): hmfit_tt.py <model> [procs]   -> fits_hm/tt_<model>.npz;   hmfit_tt.py eval <out.json> <model> ...  -> scores"""
import json
import os
import sys
from multiprocessing import Pool
import numpy as np
import hmfit as HF
import models
import fitlib as FL
import fits as FT
import run_fits as RF
import evaluate as EV

HERE = HF.HERE


def one(args):
    job, radl = args
    P, Cv, _, _, Rl, _, _ = RF.prepare(job, radl)
    out = np.full((2, 11), np.nan)
    try:
        sel = FL.choose(P, Cv)
        H, C, rl = (np.array([x[j] for x, j in zip(L, sel)]) for L in (P, Cv, Rl))
        o = np.argsort(np.linalg.norm(H, axis=1))
        H, C, rl = H[o], C[o], rl[o]
        r = FL.robust(H, C)
        keep = np.arange(len(H)) != r[4]
        H, C, rl = H[keep], C[keep], np.nan_to_num(rl[keep], nan=0.04)
        out[0, :5], out[0, 10] = r[0], r[1]
        g = FL.gfit(H, C, rl)
        out[1, :5], out[1, 10] = g[0], g[1]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out


def run(model, procs=8):
    cut = next((float(o[3:]) for o in model.split("+") if o.startswith("cut")), 1.0)
    FL.CUT = FL.CUT * cut
    Ht = dict(np.load(RF.HERE / "hits_tt.npz"))
    Ft = dict(np.load(HERE / "hmfeat_tt.npz"))
    Fm = dict(np.load(HERE / "hmfeat.npz"))
    n = Ft["keep_index"]
    assert np.array_equal(n, np.flatnonzero((~np.isnan(Ht["cand"][:, 0, :, 0, 0])).sum(1) >= 3))
    Hk = {k: Ht[k][n] for k in ("cand", "cov", "sim", "merged", "radl", "truth")}
    Hm, _ = models.apply(model, Hk, {k: v for k, v in Ft.items()}, Ftab=Fm)
    jobs = [(Hm["cand"][i], Hm["cov"][i], Hk["sim"][i], Hk["merged"][i], Hk["truth"][i], 0.0, False) for i in range(len(n))]
    radl = [Hk["radl"][i] for i in range(len(n))]
    with Pool(procs) as p:
        out = np.array(p.map(one, list(zip(jobs, radl)), chunksize=16))
    np.savez_compressed(HERE / "fits_hm" / f"tt_{model}.npz", out=out, rows=n)
    print(model, "tt:", len(out), "tracks, failed", np.isnan(out[:, :, 0]).sum(0), flush=True)


def evaluate(models_):
    Ht = dict(np.load(RF.HERE / "hits_tt.npz"))
    res = {}
    for m in models_:
        f = np.load(HERE / "fits_hm" / f"tt_{m}.npz")
        n = f["rows"]
        truth, pt, ev = Ht["truth"][n], Ht["pt"][n], Ht["event"][n]
        even = ev % 2 == 0
        g = dict(out=f["out"], V=["W", "G"])
        E = EV.tt_errors(g, truth)
        for v in ("W", "G"):
            P = g["out"][:, g["V"].index(v), :5]
            E[v + " + ttbar LUT"] = {t: EV.corrected(E[v][t], EV.lut(np.where(even, E[v][t], np.nan), P, P), t) for t in EV.TARGETS}
        base = EV.regions(np.abs(truth[:, 1]), pt) | {"prompt (|d0| < 100 um)": np.abs(truth[:, 3]) < 0.01}
        reg = {k: g_ & ~even for k, g_ in base.items()}  # odd interactions only
        res[m] = {v: {t: EV.scores(e[t], reg) for t in EV.TARGETS} for v, e in E.items()}
        res[m]["_counts"] = {k: int(x.sum()) for k, x in reg.items()}
        res[m]["_failed"] = {v: int(np.isnan(g["out"][:, i, 0]).sum()) for i, v in enumerate(g["V"])}
        np.savez_compressed(HERE / "fits_hm" / f"errors_tt_{m}.npz", **{f"{v}|{t}": e[t].astype(np.float32) for v, e in E.items() for t in EV.TARGETS},
                            pt=pt, eta=truth[:, 1], d0=truth[:, 3], odd=~even)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        json.dump(evaluate(sys.argv[3:]), open(sys.argv[2], "w"), indent=1)
    else:
        run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
