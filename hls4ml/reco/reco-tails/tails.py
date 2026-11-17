"""reco-tails step 1 (cluster): per test track diagnostics for the fat tails of the best fit.
Same refit as reco-nn/fitfeat.py (cls+fpga class errors, R2 chosen) plus: fit of the truth sim hits (pure multiple scattering seen by the same
weighted fit), R2 fit with the oracle cluster (nearest to the sim hit), per-slot hit quantities, and the truth scattering kinks of the
lower-sensor sim hits normalised by the Highland theta0 of reco-limits/limits.py.
usage (reco-hitmodel env, as reco-nn/run.sh): tails.py <test_disp|test_prompt> [procs]  -> reco-tails/tails_<split>.npz"""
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
K = 0.3 * 3.8 / 100  # 1/cm per (1/GeV)
NK = 4  # interior kinks of the lower-sensor hits (6 layers -> 4)


def kinks(Hl, rl, truth):
    """Hl [m,3] lower-sensor sim hits ordered by radius -> dphi [4], expected bend (signed by c_t) [4], bending-plane kink [4] (rad, bend removed with +sign),
    dip kink [4], theta0 [4] (Highland as limits.gsigma), all nan padded"""
    c, eta = truth[0], truth[1]
    out = np.full((5, NK), np.nan)
    m = len(Hl)
    if m < 3:
        return out
    d = np.diff(Hl, axis=0)
    sxy = np.hypot(d[:, 0], d[:, 1])
    kap = K * c
    arc = 2 * np.arcsin(np.clip(abs(kap) * sxy / 2, 0, 1)) / max(abs(kap), 1e-9)
    phi = np.arctan2(d[:, 1], d[:, 0])
    lam = np.arctan2(d[:, 2], arc)
    dphi = (np.diff(phi) + np.pi) % (2 * np.pi) - np.pi
    exp = kap * (arc[:-1] + arc[1:]) / 2
    dlam = np.diff(lam)
    cl = np.cos((lam[:-1] + lam[1:]) / 2)
    tl, p = np.sinh(eta), abs(1 / c) * np.cosh(eta)
    th = np.array([FT.theta0(rl[i + 1], Hl[i + 1, 2], p, tl) for i in range(m - 2)])
    n = m - 2
    out[0, :n], out[1, :n], out[2, :n], out[3, :n], out[4, :n] = dphi, exp, cl * dphi, dlam, th
    return out


def one(args):
    job, radl = args
    P, Cv, S, M, Rl, low, ff = RF.prepare(job[:7], radl)
    cand, sim = job[0], job[2]
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(cand[s, k, 0, 0])]
    R = dict(off_fit=np.full(5, np.nan), off_sim=np.full(5, np.nan), off_orc=np.full(5, np.nan), ff=ff, info=np.full(8, np.nan),
             slot=np.full((12, 8), np.nan), kink=np.full((5, NK), np.nan), alpha=np.nan)
    chosen, oracle = FL.choose(P, Cv), FL.choose(P, Cv, S)
    H, C = FL.ordered(P, Cv, chosen)
    Hu = np.array([p[c] for p, c in zip(P, chosen)])
    perm = np.argsort(np.linalg.norm(Hu, axis=1))
    drop_entry = -1
    try:
        w = FL.wfit(H, C)
        r = FL.robust(H, C, out=w)
        R["off_fit"] = FT.offsets(r[0], ff)
        R["info"][:] = [r[1], r[2], w[1], r[4], len(H), len(low), len(P) - len(low), np.nan]
        if r[4] >= 0:
            drop_entry = perm[r[4]]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    try:
        Ho, Co = FL.ordered(P, Cv, oracle)
        R["off_orc"] = FT.offsets(FL.robust(Ho, Co)[0], ff)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    keep = [i for i, s in enumerate(S) if not np.isnan(s).any()]
    try:
        Hs = np.array([S[i] for i in keep])
        Cs = np.array([Cv[i][0] for i in keep])
        o = np.argsort(np.linalg.norm(Hs, axis=1))
        R["off_sim"] = FT.offsets(FL.wfit(Hs[o], Cs[o])[0], ff)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    # per slot: have, simhit present, ncand, chosen != oracle (ambiguous slots), merged (chosen), pitch pull of the chosen cluster to the sim hit, |res| um, dropped
    for j, (s, k) in enumerate(ent):
        a = s * 6 + k
        sl = R["slot"][a]
        sl[0], sl[2], sl[3] = 1, len(P[j]), float(chosen[j] != oracle[j])
        sl[4] = float(M[j][chosen[j]])
        sl[7] = float(j == drop_entry)
        if not np.isnan(S[j]).any():
            sl[1] = 1
            ex, lam = HF.mid_axis(Cv[j][chosen[j]][None])
            rr = (P[j][chosen[j]] - S[j]) @ ex[0]
            sl[5], sl[6] = rr / np.sqrt(max(lam[0], 1e-12)), 1e4 * abs(rr)
    for s in range(2):
        for k in range(6):
            if np.isnan(cand[s, k, 0, 0]) and not np.isnan(sim[s, k, 0]):
                R["slot"][s * 6 + k, 1] = 2  # sim hit but no reco hit: missing
    truth = np.array(job[4], dtype=np.float64)
    if job[6]:
        truth[[1, 4]] *= -1
    kl = [i for i in keep if ent[i][0] == 0]
    if len(kl) >= 3:
        Hl = np.array([S[i] for i in kl])
        rl = np.nan_to_num(np.array([Rl[i][0] for i in kl]), nan=0.04)
        o = np.argsort(np.linalg.norm(Hl, axis=1))
        R["kink"] = kinks(Hl[o], rl[o], truth)
    return R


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
        res = pool.map(one, list(zip(jobs, radl)), chunksize=16)
    d = dict(np.load(EV.FC / "data_reco" / f"{split}.npz"))
    if N:
        d = {a: (b[:N] if getattr(b, "ndim", 0) else b) for a, b in d.items()}
    out = {}
    for key in ("off_fit", "off_sim", "off_orc"):
        o = np.array([r[key] for r in res])
        e = {}
        for i, t in enumerate(EV.TARGETS):
            y = EV.T.target(d, t)
            e[t] = 100 * ((1 + y / 100) / (1 + o[:, i] / 100) - 1) if t == "pt" else ((1e4 * d["X"][:, 3] if t == "d0" else 0.0) + o[:, i] - y) * (1e-3 if t == "phi" else 1.0)
        out[key.replace("off", "err")] = np.stack([e[t] for t in EV.TARGETS], 1)
    for key in ("info", "slot", "kink", "ff"):
        out[key] = np.array([r[key] for r in res])
    out["rows"], out["kept"] = rows, k
    out["pt"], out["eta"] = d["pt"], d["eta"]
    np.savez_compressed(HERE / f"tails_{split}.npz", **out)
    print(split, len(res), f"{time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)
