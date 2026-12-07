"""kf-next/tails: heavy-tailed multiple-scattering kink priors in the kf-holistic final fit (common.gfit with pre-kink 0.08 at 8 cm, bend pseudo-hit, Lorentz, beam line).
Row = dict(tail=None | ('t', nu, scale) | ('mix', eps, wide, core) , pre_tail=0/1 (same prior on the pre-first-stub kink), lsc=0/1 (kink variance x measured per-layer scattering ratio),
           ms (theta0^2 factor), two=1 (Gaussian fit first, heavy-tailed refinement from its solution)).
Kink prior of component r = kink/theta0:  Gaussian r^2/2 (final);  Student-t NLL (nu+1)/2 log(1 + (r/s)^2/nu);  mixture NLL -log[(1-e) N(r/core) + e N(r/(core*wide))/wide].
Each is entered as a least-squares residual sign(r) sqrt(2 (NLL(r) - NLL(0))), so the LM solver of common.gfit is reused unchanged (an IRLS / Gauss-Newton with weights NLL'(r)/r each step).
Usage (cluster, run.sh): tails.py test SET [N]            fit gun17 jobs A,B (first N muons each) -> res_{SET}.npz  (rows over [mu, coll 0/1, row, 5])
                         tails.py train SET MODE N        fit N random non-holdout training muons (MODE beam: trA,trB coll 0; free: wA,wB coll 1) -> trn_{SET}_{MODE}.npz"""
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import fits as FT

HERE = Path(__file__).resolve().parent
O = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml")
G17 = O / "reco/l1-vs-offline/gun17/fits"
T = pickle.load(open(O / "reco/kf-holistic/modtab.pkl", "rb"))
VAL = json.load(open(O / "reco/kf-limit/validate.json"))["per_layer"]
SLOPE = {k: float(np.clip(v["slope_meas"] / v["slope_model"], 0.5, 2.5)) for k, v in VAL.items()}


def ckey(t):
    return ("PS" if t["ps"] else "2S") + "|" + ("disk" if not t["barrel"] else ("barrel tilted" if abs(t["n"][2]) > 0.02 else "barrel flat"))


def layer_scale(S):
    """measured/model scattering variance per hit of assemble() (stubs ordered by |Pin|, hit = lower, then pseudo) -> per stub in that order"""
    o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
    return np.array([SLOPE.get(f"{ckey(T[S[k]['detId']])}|{int(T[S[k]['detId']]['layer'])}", 1.0) for k in o])


def rho(kind, a, b=None, c=None):
    """-> function r -> r' with 0.5 r'^2 = NLL(r) - NLL(0)"""
    if kind == "t":
        nu, s = a, b
        return lambda r: np.sign(r) * np.sqrt((nu + 1) * np.log1p((r / s) ** 2 / nu))
    eps, wide, core = a, b, c
    f = lambda r: -np.log((1 - eps) * np.exp(-0.5 * (r / core) ** 2) / core + eps * np.exp(-0.5 * (r / (core * wide)) ** 2) / (core * wide))
    f0 = f(np.zeros(1))[0]
    return lambda r: np.sign(r) * np.sqrt(np.maximum(2 * (f(r) - f0), 0))


def gfit_t(H, C, R, bs=None, ms=1.0, pre=0.08, sm=8.0, tail=None, pre_tail=0, lsc=None, two=1):
    """K.gfit (pre > 0 branch) with the kink prior replaced; -> params, chi2 (white residual^2 sum), n LM function evaluations"""
    from scipy.optimize import least_squares
    w, S, A = FL._w(H, C)
    n, q = len(H), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    p_tot = pt * np.sqrt(1 + q[4] ** 2)
    msv = ms * (np.ones(n - 1) if lsc is None else lsc[:n - 1])
    th = K.theta0(R[:-1], H[:-1, 2], p_tot, q[4], 1.0) * np.sqrt(msv)
    x = pre * np.sqrt(1 + q[4] ** 2)
    th0 = np.sqrt(ms) * 0.0136 / p_tot * np.sqrt(x) * (1 + 0.038 * np.log(x))
    nk = 2 * (n - 1)
    white = lambda v: np.einsum("nij,nj->ni", A, H - K.traj_pre(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], sm)).ravel()
    x0 = np.r_[q, np.zeros(nk + 2)]
    xs = np.r_[S, np.repeat(th, 2), th0, th0]
    sc = np.r_[np.repeat(th, 2), th0, th0]
    def mk(f, fp):
        def res(v):
            r = v[5 + n:] / sc
            r = np.r_[f(r[:nk]), fp(r[nk:])]
            return np.r_[white(v), r] if bs is None else np.r_[white(v), r, v[2] / bs]
        return res
    ident = lambda r: r
    g = least_squares(mk(ident, ident), x0, method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
    nf = g.nfev
    if tail is not None:
        f = rho(*tail)
        g = least_squares(mk(f, f if pre_tail else ident), g.x if two else x0, method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
        nf += g.nfev
    wr = white(g.x).reshape(-1, 3)
    return FL.params(H, g.x[:5]), 2 * g.cost, nf


def R(tail=None, pre_tail=0, lsc=0, ms=1.0, two=1):
    return dict(tail=tail, pre_tail=pre_tail, lsc=lsc, ms=ms, two=two)


ROWSETS = {
    "tune1": {"final": R(), "t3": R(("t", 3.0, 1.0)), "t5": R(("t", 5.0, 1.0)), "t10": R(("t", 10.0, 1.0)), "t3 s.8": R(("t", 3.0, 0.8)), "t5 s.9": R(("t", 5.0, 0.9)),
              "mix .05 x3": R(("mix", 0.05, 3.0, 1.0)), "mix .05 x5": R(("mix", 0.05, 5.0, 1.0)), "mix .2 x3": R(("mix", 0.2, 3.0, 1.0)), "mix .2 x3 c.9": R(("mix", 0.2, 3.0, 0.9)),
              "lsc": R(lsc=1), "ms .85": R(ms=0.85), "ms 1.2": R(ms=1.2), "t5 pre": R(("t", 5.0, 1.0), pre_tail=1), "t5 one-stage": R(("t", 5.0, 1.0), two=0)},
    "tune2": {"final": R(), "mix .2 x3": R(("mix", 0.2, 3.0, 1.0)), "mix .3 x3": R(("mix", 0.3, 3.0, 1.0)), "mix .4 x2.5": R(("mix", 0.4, 2.5, 1.0)), "mix .2 x4": R(("mix", 0.2, 4.0, 1.0)),
              "mix .3 x3 c.9": R(("mix", 0.3, 3.0, 0.9)), "mix .2 x3 lsc": R(("mix", 0.2, 3.0, 1.0), lsc=1), "lsc": R(lsc=1), "mix .2 x3 pre": R(("mix", 0.2, 3.0, 1.0), pre_tail=1), "t3 s.8 lsc": R(("t", 3.0, 0.8), lsc=1)},
    "test3": {"mix .2 x3": R(("mix", 0.2, 3.0, 1.0)), "t5 s.9": R(("t", 5.0, 0.9)), "lsc": R(lsc=1)},
    "tr3": {"final": R(), "mix .2 x3": R(("mix", 0.2, 3.0, 1.0)), "t5 s.9": R(("t", 5.0, 0.9)), "lsc": R(lsc=1)},
    "check": {"final": R(), "t5": R(("t", 5.0, 1.0)), "mix": R(("mix", 0.1, 4.0, 1.0)), "lsc": R(lsc=1)},
}


def run_row(spec, S, beam):
    H, C, Rr, si, isps = K.assemble(S, T, lorentz=True, bend=True, bend_w=1.0, bend_quant=True, rd=1.0)
    bs = FL.BS if beam else None
    lsc = None
    if spec["lsc"]:
        ls = layer_scale(S)
        lsc = np.where(Rr > 0, ls[si], 1.0)
    return gfit_t(H, C, Rr, bs, spec["ms"], 0.08, 8.0, spec["tail"], spec["pre_tail"], lsc, spec["two"])


def one(job):
    rows = ROWS
    res = np.full((2, len(rows), 5), np.nan)
    nf = np.zeros((2, len(rows)), int)
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        for r, (name, spec) in enumerate(rows.items()):
            try:
                p, _, n = run_row(spec, job["off"][c]["stubs"], c == 0)
                res[c, r], nf[c, r] = p, n
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                pass
    return res, nf


def load_test(limit=None):
    out = []
    for n in "AB":
        js = pickle.load(open(G17 / f"jobs_{n}.pkl", "rb"))[:limit]
        for j in js:
            out.append(dict(evt=j["evt"] + (10_000_000 if n == "B" else 0), tp=j["tp"], q=j["q"], pt=j["pt"], eta=j["eta"], phi=j["phi"], d0h=j["d0h"], z0h=j["z0h"],
                            off={c: dict(stubs=o["stubs"]) for c, o in j["off"].items()}))
    return out


def load_train(mode, N, seed=1):
    import run_feat as RF
    d = O / "kalman/kf-nn/data"
    files, colls = ([d / "trA.npz", d / "trB.npz"], [0]) if mode == "beam" else ([d / "wA.npz", d / "wB.npz"], [1])
    jobs = RF.jobs_prep([str(f) for f in files], colls, True)
    jobs = [j for j in jobs if (j["evt"] // 7) % 10 != 0 and j["pt"] < float(os.environ.get("TR_PTMAX", 1e9))]  # kf-nn holdout excluded; TR_PTMAX: low-pT training subset
    rng = np.random.default_rng(seed)
    ix = np.sort(rng.choice(len(jobs), min(N, len(jobs)), replace=False))
    return [dict(evt=jobs[i]["evt"], pt=jobs[i]["pt"], eta=jobs[i]["eta"], phi=jobs[i]["phi"], d0h=jobs[i]["d0h"], z0h=jobs[i]["z0h"], off=jobs[i]["off"]) for i in ix], len(jobs)


def main():
    global ROWS
    a = sys.argv[1:]
    ROWS = ROWSETS[a[1]]
    if a[0] == "test":
        jobs = load_test(int(a[2]) if len(a) > 2 else None)
        tag = f"res_{a[1]}" + (f"_n{a[2]}" if len(a) > 2 else "")
    else:
        jobs, ntot = load_train(a[2], int(a[3]))
        tag = f"trn_{a[1]}_{a[2]}"
        print("training muons available (non-holdout)", ntot, flush=True)
    print(len(jobs), "muons", list(ROWS), flush=True)
    with Pool(int(os.environ.get("RI_PROCS", 12))) as p:
        out = p.map(one, jobs, chunksize=8)
    res, nf = np.array([o[0] for o in out]), np.array([o[1] for o in out])
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(HERE / f"{tag}.npz", res=res, nf=nf, rows=np.array(list(ROWS)), **meta)
    print("done", tag, "NaN fraction per row (beam):", np.isnan(res[:, 0, :, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    main()
