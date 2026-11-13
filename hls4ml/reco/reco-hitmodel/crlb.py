"""Cramer-Rao floors with a hit-error model, reco-limits/limits.py's method: the fit covariance (J^T W J)^-1 at the true trajectory (the simhit
positions of the displaced test tracks), propagated to (d0, z0, phi, pT, eta); first cluster of each simhit, both sensors.
  both  : Gaussian errors, wfit's predicted sigma           ms : + multiple scattering (limits.gsigma: two Highland kinks per hit)
usage: crlb.py <model> [<model> ...]  -> crlb_<model>.npz (per track [2, 5]: both, ms)   then 'summary' prints the 1 sigma resolution per group"""
import os, sys
from multiprocessing import Pool
import numpy as np
import hmfit as HF
import fitlib as FL
import fits as FT
import run_fits as RF
import limits as L
import evaluate as EV

HERE = HF.HERE


def one(args):
    job, radl = args
    cand = job[0]
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(cand[s, k, 0, 0])]
    P, Cv, S, _, Rl, _, _ = RF.prepare(job[:7], radl)
    out = np.full((2, 5), np.nan)
    keep = [i for i, s in enumerate(S) if not np.isnan(s).any()]
    H = np.array([S[i] for i in keep])
    C = np.array([Cv[i][0] for i in keep])
    rl = np.nan_to_num(np.array([Rl[i][0] for i in keep]), nan=0.04)
    o = np.argsort(np.linalg.norm(H, axis=1))
    H, C, rl = H[o], C[o], rl[o]
    try:
        out[0] = FL.wfit(H, C)[3]
        out[1] = L.gsigma(H, C, rl)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out


def run(model, split="test_disp", procs=8):
    import models
    H, F = HF.load_all()
    Hm, _ = models.apply(model, H, F)
    jobs, rows, k = HF.jobs_for(split, Hm)
    radl = [H["radl"][j] for j in k]
    with Pool(procs) as p:
        out = np.array(p.map(one, list(zip(jobs, radl)), chunksize=16))
    np.savez_compressed(HERE / "fits_hm" / f"crlb_{model}_{split}.npz", out=out)
    print(model, "floors done, failed", np.isnan(out[:, :, 0]).sum(0), flush=True)


def summary(models, split="test_disp"):
    d = dict(np.load(EV.FC / "data_reco" / f"{split}.npz"))
    reg = EV.regions(d["eta"], d["pt"])
    rng = np.random.default_rng(0)
    res = {}
    for m in models:
        f = np.load(HERE / "fits_hm" / f"crlb_{m}_{split}.npz")["out"]
        res[m] = {}
        for v, nm in enumerate(("both", "ms")):
            res[m][nm] = {}
            for i, t in enumerate(EV.TARGETS):
                s = f[:, v, i]
                ok = np.isfinite(s)
                res[m][nm][t] = {g: EV.s68((rng.normal(size=(20, ok[mk].sum())) * s[mk][ok[mk]]).ravel()) for g, mk in reg.items()}
    return res


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
