"""reco-tails step 2 (cluster): counterfactual fits per test track.
 w_act : W fit (no hit dropped) on the chosen clusters           (what the robust drop changes)
 sim_g : R2 fit of the truth sim hits + Gaussian hit noise N(0, C) of the first cluster's class-error matrix, K draws  (real scattering, Gaussian readout)
 simw_g: same draws, W fit (no drop)
usage (reco-nn/run.sh env): tails2.py <test_disp|test_prompt> [procs]  -> reco-tails/tails2_<split>.npz"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import hmfit as HF
import fitlib as FL
import fits as FT
import run_fits as RF
import models
import evaluate as EV

HERE = Path(__file__).resolve().parent
K = 8


def one(args):
    i, job, radl = args
    P, Cv, S, M, Rl, low, ff = RF.prepare(job[:7], radl)
    out = dict(w_act=np.full(5, np.nan), sim_g=np.full((K, 5), np.nan), simw_g=np.full((K, 5), np.nan))
    chosen = FL.choose(P, Cv)
    H, C = FL.ordered(P, Cv, chosen)
    try:
        out["w_act"] = FT.offsets(FL.wfit(H, C)[0], ff)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    keep = [j for j, s in enumerate(S) if not np.isnan(s).any()]
    Hs = np.array([S[j] for j in keep])
    Cs = np.array([Cv[j][0] for j in keep])
    o = np.argsort(np.linalg.norm(Hs, axis=1))
    Hs, Cs = Hs[o], Cs[o]
    L = np.linalg.cholesky(Cs + FT.EPS * np.eye(3))
    rng = np.random.default_rng(1000 + i)
    for k in range(K):
        Hn = Hs + np.einsum("nij,nj->ni", L, rng.normal(size=Hs.shape))
        try:
            w = FL.wfit(Hn, Cs)
            out["simw_g"][k] = FT.offsets(w[0], ff)
            out["sim_g"][k] = FT.offsets(FL.robust(Hn, Cs, out=w)[0], ff)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    return out


def conv(o, d):
    e = {}
    for i, t in enumerate(EV.TARGETS):
        y = EV.T.target(d, t)
        yy = y.reshape((-1,) + (1,) * (o.ndim - 2))
        x0 = (1e4 * d["X"][:, 3]).reshape(yy.shape)
        e[t] = 100 * ((1 + yy / 100) / (1 + o[..., i] / 100) - 1) if t == "pt" else ((x0 if t == "d0" else 0.0) + o[..., i] - yy) * (1e-3 if t == "phi" else 1.0)
    return np.stack([e[t] for t in EV.TARGETS], -1)


def main(split, procs):
    Hh, F = HF.load_all()
    Hm, _ = models.apply("cls+fpga", Hh, F)
    jobs, rows, k = HF.jobs_for(split, Hm)
    N = int(os.environ.get("TAILS_N", 0))
    if N:
        jobs, rows, k = jobs[:N], rows[:N], k[:N]
    radl = [Hh["radl"][j] for j in k]
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(one, [(i, j, r) for i, (j, r) in enumerate(zip(jobs, radl))], chunksize=8)
    d = dict(np.load(EV.FC / "data_reco" / f"{split}.npz"))
    if N:
        d = {a: (b[:N] if getattr(b, "ndim", 0) else b) for a, b in d.items()}
    out = {key: conv(np.array([r[key] for r in res]), d) for key in ("w_act", "sim_g", "simw_g")}
    np.savez_compressed(HERE / f"tails2_{split}.npz", **out)
    print(split, len(res), f"{time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)
