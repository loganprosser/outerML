"""Every fit variant of fitlib.py on every track: the muon test tracks (prompt and displaced copies), 200k rows of the muon training
set (for the lookup tables) and the ttbar PU200 tracks. Hits from extract.py (all clusters of each simhit, both sensors).
Variants (VARIANTS), per track: params (5, FastFit conventions), offsets from FastFit (5, train.py target units, fits.offsets),
predicted 1 sigma (5, evaluate.py units; W and R2 fits only), chi2, ndf, and a last field: R2: index of the dropped hit (-1: none);
beam variant: chi2 increase from the beam-line measurement. Per track also INFO. Displaced copies and mirrors as fpga-config/data.py
(hits-signal's re-propagation, applied to every cluster and simhit of the track). Writes fits_{test_prompt,test_disp,train,tt}.npz.

Run on lnx4555 from outerML:
  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv \
    PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve ../venv/bin/python hls4ml/reco/reco-improve/run_fits.py
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fitlib as FL
import fits as FT

HERE = Path(__file__).resolve().parent
hs = FT.hs
VARIANTS = ("FastFit", "W2 first", "R2 first", "W2 oracle", "R2 oracle", "W2 chosen", "R2 chosen", "R2 chosen + beam", "FPGA first",
            "FPGA chosen")
INFO = ("ambiguous", "merged first", "merged chosen", "lower hits", "upper hits", "chosen != first", "oracle != first")
N_TRAIN = 200_000


def prepare(job, radl=None):
    """one track's clusters per (sensor, slot), mirrored and displaced as fpga-config/data.py; FastFit on the first lower clusters
    -> clusters P, error matrices Cv, simhits S, merged flags M, radL (if given), lower entries, FastFit"""
    cand, cov, sim, merged, truth, delta, mirror = job
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(cand[s, k, 0, 0])]
    P = [cand[s, k][~np.isnan(cand[s, k, :, 0])].astype(np.float64) for s, k in ent]
    Cv = [np.array([FT.cov3(c) for c in cov[s, k][:len(p)]]) for (s, k), p in zip(ent, P)]
    S = [sim[s, k].astype(np.float64) for s, k in ent]
    M = [merged[s, k][:len(p)] for (s, k), p in zip(ent, P)]
    Rl = None if radl is None else [radl[s, k][:len(p)] for (s, k), p in zip(ent, P)]
    truth = np.array(truth, dtype=np.float64)
    if mirror:  # as fits.one
        for p, c, s in zip(P, Cv, S):
            p[:, 2] *= -1
            s[2] *= -1
            c[:, :2, 2] *= -1
            c[:, 2, :2] *= -1
        truth[[1, 4]] *= -1
    if delta:  # every point of the track in one call, ordered by radius (repropagate takes the direction from the first and last)
        pts = np.r_[np.concatenate(P), np.array([s for s in S if not np.isnan(s).any()]).reshape(-1, 3)]
        o = np.argsort(np.hypot(pts[:, 0], pts[:, 1]))
        moved = np.empty_like(pts)
        moved[o] = hs.repropagate(pts[o], truth, delta)[0]
        n = np.cumsum([0] + [len(p) for p in P])
        P = [moved[a:b] for a, b in zip(n[:-1], n[1:])]
        it = iter(moved[n[-1]:])
        S = [s if np.isnan(s).any() else next(it) for s in S]
    low = [i for i, (s, _) in enumerate(ent) if s == 0]
    ff = FT.fit_helix_xyz_pca_linearized(np.array([P[i][0] for i in low])).astype(np.float64)
    return P, Cv, S, M, Rl, low, ff


def one(job):
    P, Cv, S, M, _, low, ff = prepare(job)
    out = np.full((len(VARIANTS), 18), np.nan)
    out[0, :5], out[0, 5:10] = ff, 0.0
    first = [0] * len(P)
    oracle, chosen = FL.choose(P, Cv, S), FL.choose(P, Cv)
    put = lambda v, p, rest: out.__setitem__((VARIANTS.index(v), slice(None)), np.r_[p, FT.offsets(p, ff), rest])
    for tag, sel in (("first", first), ("oracle", oracle), ("chosen", chosen)):
        H, C = FL.ordered(P, Cv, sel)
        try:
            w = FL.wfit(H, C)
            put(f"W2 {tag}", w[0], np.r_[w[3], w[1], w[2], -1])
            r = FL.robust(H, C, out=w)
            put(f"R2 {tag}", r[0], np.r_[r[3], r[1], r[2], r[4]])
            if tag == "chosen":
                keep = np.arange(len(H)) != r[4]
                b = FL.wfit(H[keep], C[keep], FL.BS)
                put("R2 chosen + beam", b[0], np.r_[b[3], b[1], b[2], b[1] - r[1]])
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
        if tag != "oracle":
            lower = np.array([P[i][sel[i]] for i in low])
            try:
                put(f"FPGA {tag}", FL.fpga(H, C, lower[np.argsort(np.linalg.norm(lower, axis=1))]), np.full(8, np.nan))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                pass
    info = [sum(len(p) > 1 for p in P), sum(m[0] for m in M), sum(m[j] for m, j in zip(M, chosen)), len(low), len(P) - len(low),
            chosen != first, oracle != first]
    return out, np.array(info, dtype=np.float64)


def run(jobs, name, **extra):
    with Pool(int(os.environ.get("RI_PROCS", 96))) as pool:
        res = pool.map(one, jobs, chunksize=16)
    out, info = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    np.savez_compressed(HERE / f"fits_{name}.npz", out=out, info=info, variants=VARIANTS, info_names=INFO, **extra)
    print(f"{name}: {len(out):,} tracks, failed " + ", ".join(f"{v} {np.isnan(out[:, i, 0]).sum()}" for i, v in enumerate(VARIANTS)),
          flush=True)


def mu_jobs(names=("test_prompt", "test_disp", "train_disp")):
    """name -> (jobs, dataset rows, radL per job): the muon test tracks and N_TRAIN training rows, checked against the reco CSV"""
    H = dict(np.load(HERE / "hits_mu.npz"))
    keep = (~np.isnan(H["cand"][:, 0, :, 0, 0])).sum(1) >= 3  # as fits.jobs: rows with >= 3 lower reco hits
    H = {k: v[keep] for k, v in H.items() if k in ("cand", "cov", "sim", "merged", "radl")}
    J = FT.D.jobs()
    snn = FT.D.module("snn_train", HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    sp = np.load(hs.OUT / "split.npz")
    idx = dict(test_prompt=va, test_disp=va, train_disp=np.tile(sp["fit"], hs.K))
    out = {}
    for name in names:
        i = idx[name]
        rows, T, d, m, _, _ = J[name]
        sel = np.arange(len(i)) if name != "train_disp" else np.sort(np.random.default_rng(0).choice(len(i), N_TRAIN, replace=False))
        k = i[sel]
        csv = rows[sel][:, [g[c] for g in hs.GROUPS for c in "xyz"]].reshape(len(sel), 6, 3)
        mine = H["cand"][k, 0, :, 0]
        ok = ~np.isnan(mine[..., 0])
        assert np.array_equal(ok, rows[sel][:, [g["mask"] for g in hs.GROUPS]] > 0.5), name  # same hits present
        print(f"{name}: lower first clusters vs the reco CSV, max |diff| {np.abs(mine[ok] - csv[ok]).max():.1e} cm", flush=True)
        out[name] = ([(H["cand"][j], H["cov"][j], H["sim"][j], H["merged"][j], T[a], d[a], m[a]) for j, a in zip(k, sel)], sel,
                     [H["radl"][j] for j in k])
    return out


def tt_jobs():
    """(jobs, track rows, radL per job) of the ttbar tracks with >= 3 lower clusters"""
    H = dict(np.load(HERE / "hits_tt.npz"))  # in memory: a lazy npz decompresses the whole array on every H[k][j]
    n = np.flatnonzero((~np.isnan(H["cand"][:, 0, :, 0, 0])).sum(1) >= 3)
    return [(H["cand"][j], H["cov"][j], H["sim"][j], H["merged"][j], H["truth"][j], 0.0, False) for j in n], n, [H["radl"][j] for j in n]


def muon():
    for name, (jobs, sel, _) in mu_jobs().items():
        run(jobs, "train" if name == "train_disp" else name, rows=sel)


def ttbar():
    jobs, n, _ = tt_jobs()
    run(jobs, "tt", rows=n)


if __name__ == "__main__":
    if "--check" in sys.argv:  # covariance prediction against the scatter of a toy: exact helix + Gaussian hit errors
        rng = np.random.default_rng(1)
        p = np.array([1 / 2000, 0.3, 0.01, 1.0, 0.5])
        s = np.sort(rng.uniform(25, 110, 6))
        hits = FL.F3.helix(p, s)
        C = np.array([np.diag([30e-4, 30e-4, 0.04]) ** 2 for _ in s])
        fits = [FL.wfit(hits + rng.normal(0, 1, hits.shape) * [30e-4, 30e-4, 0.04], C) for _ in range(400)]
        true = FL.params(hits, p)
        e = np.array([FT.offsets(f[0], true) for f in fits])  # d0, z0 um; phi urad; pt %; eta 1e-4
        e[:, 2] /= 1e3
        print("toy: scatter / predicted sigma (d0 z0 phi pt eta):", np.round(e.std(0) / np.median([f[3] for f in fits], 0), 2))
    else:
        muon() if "--tt" not in sys.argv else None
        ttbar() if "--mu" not in sys.argv else None
