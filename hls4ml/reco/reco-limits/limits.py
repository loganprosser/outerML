"""reco-limits: what accuracy the reco hits allow, track by track, and what each method reaches on the same tracks.
  floor  : the 1 sigma error of the best unbiased estimator if every hit error were Gaussian with the given error matrix (Cramer-Rao):
           the fit covariance (J^T W J)^-1 at the true trajectory (the simhit positions, so J is the true geometry), propagated to
           (d0, z0, phi, pT, eta). Hits: the first cluster the file links to each simhit, lower sensor or both. Variants:
             low     lower sensors, the ph2 error matrices as stated
             both    both sensors, stated
             cal     both, the precise axis scaled by the 1 sigma width (P84.13 - P15.87)/2 of its pull per class (reco-improve hit pulls; the coarse axis
                     already matches: its rms is the stated sigma, the box of a strip or macro-pixel)
             cal+ms  cal + multiple scattering (two kinks after every hit with a Highland prior from ph2_radL, as reco-study's G)
  errors : estimate - truth of FastFit, the deck's nets retrained on reco hits (phi-frame runs10_reco, deck frame, 3-seed mean, fixed
           point), the robust fit on chi2-chosen clusters + lookup table (reco-improve "R2 chosen + LUT"), the deck's sim-hit nets
           (sim_errors.npz from sim_errors.py on the Mac). Muon test tracks: displaced (+-2 mm) copies for all five parameters.
  ttbar  : odd interactions; floors both / cal+ms, and the observed W and G fits (reco-improve beam_scan).
Units: d0, z0 um; phi mrad; pT (pT_pred - pT_true) / pT_true in %; eta 1e-4. Writes limits.npz.

Run on lnx4555 from outerML (environment as reco-improve/run.sh):  ../venv/bin/python hls4ml/reco/reco-limits/limits.py
"""
import glob
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
RI, HL = HERE.parent / "reco-improve", HERE.parents[1]
sys.path.insert(0, str(HL / "fpga-config"))
import beam_scan as BS  # noqa: E402
import evaluate as A  # noqa: E402
import fitlib as FL  # noqa: E402
import fits as FT  # noqa: E402
import run_fits as R  # noqa: E402
from train import target  # noqa: E402

T5 = ("d0", "z0", "phi", "pt", "eta")
FLOORS = ("low", "both", "cal", "cal+ms")
NETS = dict(d0=("16x16", "ff_cl"), z0=("8x8", "ff_cl"), phi=("8x8", "ff_cl"), eta=("8x8", "ff_cl"), pt=("8x8", "ff_local"))
PULL = json.loads((RI / "results.json").read_text())["hits_mu"]["oracle"]  # 1 sigma width (P84.13 - P15.87)/2 of (cluster - simhit) / sigma per class


def factor(sensor, coarse_cm, z):
    """precise-axis scale for a hit's class, as evaluate.hit_pulls (PS: long axis < 0.5 cm; barrel: |z| < 120 cm)"""
    cls = f"{('lower', 'upper')[sensor]} {'PS' if coarse_cm < 0.5 else '2S'} {'barrel' if abs(z) < 120 else 'disk'}"
    return PULL[cls]["precise"]["s68"] if cls in PULL else 1.0


def calibrate(C, sensors, pts):
    lam, U = np.linalg.eigh(C + FT.EPS * np.eye(3))
    f = np.array([factor(s, np.sqrt(l[2]), p[2]) for s, l, p in zip(sensors, lam, pts)])
    lam[:, 1] *= f ** 2
    return np.einsum("nij,nj,nkj->nik", U, lam, U) - FT.EPS * np.eye(3)


def gsigma(hits, C, radl):
    """predicted sigma of FL.gfit (W + Highland kinks) at its solution"""
    w, S, A_ = FL._w(hits, C)
    n, q = len(hits), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = FT.theta0(radl[:-1], hits[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4])
    white = lambda x: np.einsum("nij,nj->ni", A_, hits - FT.traj(x[:5], x[5:5 + n], x[5 + n:].reshape(-1, 2))).ravel()
    xs = np.r_[S, np.repeat(th, 2)]
    g = least_squares(lambda x: np.r_[white(x), x[5 + n:] / np.repeat(th, 2)], np.r_[q, np.zeros(2 * (n - 1))], method="lm",
                      x_scale=xs, xtol=1e-12, ftol=1e-12)
    JS = g.jac * xs
    cov = (xs[:, None] * np.linalg.pinv(JS.T @ JS) * xs[None, :])[:5, :5]
    return FL.sigma(hits, g.x[:5], cov)


def one(args):
    """floors of one track: [variant, 5] (nan where a fit fails)"""
    job, radl, variants = args
    cand = job[0]
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(cand[s, k, 0, 0])]
    P, Cv, S, _, Rl, _, _ = R.prepare(job, radl)
    out = np.full((len(FLOORS), 5), np.nan)
    keep = [i for i, s in enumerate(S) if not np.isnan(s).any()]
    sens = np.array([ent[i][0] for i in keep])
    H = np.array([S[i] for i in keep])
    C = np.array([Cv[i][0] for i in keep])
    rl = np.nan_to_num(np.array([Rl[i][0] for i in keep]), nan=0.04)
    o = np.argsort(np.linalg.norm(H, axis=1))
    H, C, rl, sens = H[o], C[o], rl[o], sens[o]
    Cc = calibrate(C, sens, H)
    for v, name in enumerate(FLOORS):
        if name not in variants:
            continue
        try:
            if name == "low":
                m = sens == 0
                out[v] = FL.wfit(H[m], C[m])[3]
            elif name == "both":
                out[v] = FL.wfit(H, C)[3]
            elif name == "cal":
                out[v] = FL.wfit(H, Cc)[3]
            else:
                out[v] = gsigma(H, Cc, rl)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    return out


def floors(jobs, radl, variants=FLOORS):
    with Pool(int(os.environ.get("RL_PROCS", 48))) as pool:
        return np.array(pool.map(one, [(j, r, variants) for j, r in zip(jobs, radl)], chunksize=16))


def nets(d, tag):
    """the deck's nets retrained on reco hits (phi-frame/runs10_reco, deck frame): lr with the best mean holdout NLL, mean of 3 seeds"""
    E = {}
    for t, (size, feat) in NETS.items():
        stem = HL / "phi-frame" / "runs10_reco" / size / f"{t}_{feat}"
        files = glob.glob(f"{stem}_lr*_seed*.json")
        lrs = sorted({re.search(r"_lr([0-9.e-]+)_seed", f).group(1) for f in files})
        seeds = sorted({int(re.search(r"_seed(\d+)\.json", f).group(1)) for f in files})
        nll = {lr: np.mean([json.loads(Path(f"{stem}_lr{lr}_seed{sd}.json").read_text())["best_hold_nll"] for sd in seeds]) for lr in lrs}
        lr = min(nll, key=nll.get)
        p = np.mean([np.load(f"{stem}_lr{lr}_seed{sd}.npz")[f"{tag}_fixq_pred_um"] for sd in seeds[:3]], 0)
        y = target(d, t)
        E[t] = 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)
        print(f"reco net {t}: {size} {feat}, lr {lr}, seeds {seeds[:3]} of {len(seeds)}", flush=True)
    return E


def fastfit(d):
    """FastFit - truth; the pT target is FastFit's own relative error"""
    return {t: target(d, t) if t == "pt" else
            ((1e4 * d["X"][:, 3] if t == "d0" else 0.0) - target(d, t)) * (1e-3 if t == "phi" else 1.0) for t in T5}


def main():
    out = {}
    B = np.load(HERE.parent / "best_vs_sim_reco.npz")
    SIM = np.load(HERE / "sim_errors.npz")
    jobs, sel, radl = R.mu_jobs(("test_disp",))["test_disp"]
    d = dict(np.load(HL / "fpga-config" / "data_reco" / "test_disp.npz"))
    dp = dict(np.load(HL / "phi-frame" / "data_reco" / "test_disp.npz"))
    ds = dict(np.load(HL / "fpga-config" / "data" / "test_disp.npz"))
    for c in ("pt", "eta", "d0", "z0", "c_t"):  # every source holds the same tracks in the same order
        for name, x in (("phi-frame reco", dp[c]), ("sim", ds[c]), ("reco-improve", B[f"test_disp|truth|{c}"]), ("sim_errors", SIM[f"truth_{c}"])):
            assert np.allclose(x, d[c]), (c, name)
    assert len(jobs) == len(d["pt"]) and np.array_equal(sel, np.arange(len(sel)))
    out |= {"mu_pt": d["pt"], "mu_eta": d["eta"]}
    E = dict(fastfit_reco=fastfit(d), fastfit_sim=fastfit(ds), net_reco=nets(dp, "disp"),
             fit_reco={t: B[f"test_disp|R2 chosen + LUT|{t}"].astype(np.float64) for t in T5}, net_sim={t: SIM[t] for t in T5})
    for m, e in E.items():
        for t in T5:
            out[f"mu_err|{m}|{t}"] = e[t]
    F = floors(jobs, radl)
    for v, name in enumerate(FLOORS):
        out[f"mu_floor|{name}"] = F[:, v]
    print(f"muon floors: failed {np.isnan(F).any(2).sum(0)} of {len(F)}", flush=True)
    # ttbar, odd interactions
    tj, rows, trl = R.tt_jobs()
    Ht = dict(np.load(RI / "hits_tt.npz"))
    odd = Ht["event"][rows] % 2 == 1
    truth = Ht["truth"][rows]
    f = BS.derived(np.load(RI / "scan_tt.npz")["out"])
    Et = A.tt_errors(f, truth)
    idx = np.flatnonzero(odd)
    Ft = floors([tj[i] for i in idx], [trl[i] for i in idx], ("both", "cal", "cal+ms"))
    out |= {"tt_pt": Ht["pt"][rows][idx], "tt_eta": truth[idx, 1], "tt_d0": truth[idx, 3]}
    for m in ("W", "G"):
        for t in T5:
            out[f"tt_err|{m}|{t}"] = Et[m][t][idx]
    for v, name in enumerate(FLOORS):
        out[f"tt_floor|{name}"] = Ft[:, v]
    print(f"ttbar floors: {len(idx):,} tracks, failed {np.isnan(Ft).any(2).sum(0)}", flush=True)
    np.savez_compressed(HERE / "limits.npz", **out)
    # quick look: 1 sigma resolution of each method, and of the floors (one Gaussian draw per track, 20 draws)
    rng = np.random.default_rng(0)
    for i, t in enumerate(T5):
        obs = " | ".join(f"{m} {A.s68(out[f'mu_err|{m}|{t}']):.4g}" for m in E)
        fl = " | ".join(f"{n} {A.s68((rng.normal(size=(20, len(F))) * F[:, v, i]).ravel()):.4g}" for v, n in enumerate(FLOORS))
        print(f"mu {t:4s}: {obs} || floor {fl}", flush=True)
    for i, t in enumerate(T5):
        obs = " | ".join(f"{m} {A.s68(out[f'tt_err|{m}|{t}']):.4g}" for m in ("W", "G"))
        fl = " | ".join(f"{n} {A.s68((rng.normal(size=(20, len(Ft))) * Ft[:, v, i]).ravel()):.4g}" for v, n in enumerate(FLOORS) if n != "low")
        print(f"tt {t:4s}: {obs} || floor {fl}", flush=True)


if __name__ == "__main__":
    main()
