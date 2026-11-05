"""Can an FPGA do the robust weighted fit? The fit of fits.py / fits2.py is an iterative orthogonal-distance fit with a leave-one-out search.
Here the FPGA-shaped version, as a linearised track fitter works: a fixed number of Gauss-Newton steps on the 5 helix parameters from
the FastFit seed (Kasa circle + equal-weight z line, both closed form), then one chi2-based hit removal and one more step.
  odr : the converged fit's own model with a fixed number of steps: 5 helix parameters + one arc length per hit, each 3D residual
        whitened with the hit's full error matrix. The arc lengths drop out per hit (Schur complement), so a step is still a 5x5 solve.
  proj: a simpler measurement model, for reference: barrel hits (|z| < 120 cm) measure r-phi and z at their measured radius, disk
        hits r-phi and r at their measured z, with the error matrix projected on those 2 directions (ignores tilted modules and any
        error along the third direction).
  Removal: the hit with the largest chi2 contribution, if above CUT, then one more step.
Variants: odr 1, 2, 3 steps, odr 2 steps + removal, proj 2 steps + removal; lower-sensor hits and both sensors. Compared with the converged fits.
Rough cost: multiplies per step ~ MULS_PER_HIT per hit + 60 (5x5 Cholesky), at 22 tracks per 108 clocks (fpga-config/train.py's dsp()).
Writes reco-study/lin.json.

Run on lnx4555 from outerML (as extras.py):
  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study \
    ../venv/bin/python hls4ml/reco/reco-study/lin.py
"""
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fits as FT

HERE = Path(__file__).resolve().parent
F3, hs, GROUPS = FT.F3, FT.hs, FT.GROUPS
CUT = 11.0
VARIANTS = ("odr 1 step", "odr 2 steps", "odr 3 steps", "odr 2 steps + removal", "proj 2 steps + removal")
SPEC = ((1, False, "odr"), (2, False, "odr"), (3, False, "odr"), (2, True, "odr"), (2, True, "proj"))
MULS_PER_HIT, MULS_SOLVE, N_TRK, CYCLES = 150, 60, 22, 108  # odr: 3x6 Jacobian, whitening, per-hit Schur update


def project(hits, C):
    """per hit: barrel? and the 2 measured directions (unit vectors) and their 2x2 covariance"""
    barrel = np.abs(hits[:, 2]) < FT.Z_DISK
    phi = np.arctan2(hits[:, 1], hits[:, 0])
    ephi = np.stack([-np.sin(phi), np.cos(phi), 0 * phi], 1)
    er = np.stack([np.cos(phi), np.sin(phi), 0 * phi], 1)
    ez = np.tile([0.0, 0.0, 1.0], (len(hits), 1))
    second = np.where(barrel[:, None], ez, er)
    D = np.stack([ephi, second], 1)  # [n, 2, 3]
    V = np.einsum("nai,nij,nbj->nab", D, C, D) + FT.EPS * np.eye(2)
    return barrel, D, V


def predict(p, hits, barrel):
    """helix point per hit: at the measured radius (barrel, 4 Newton steps on the arc length) or the measured z (disk)"""
    r = np.hypot(hits[:, 0], hits[:, 1])
    s = np.where(barrel, r, (hits[:, 2] - p[3]) / (p[4] if abs(p[4]) > 1e-6 else 1e-6))
    k, f0 = p[0], p[1]
    for _ in range(4):
        P = F3.helix(p, s)
        rr = np.hypot(P[:, 0], P[:, 1])
        drds = (P[:, 0] * np.cos(f0 + k * s) + P[:, 1] * np.sin(f0 + k * s)) / np.maximum(rr, 1e-9)
        s = np.where(barrel, s - (rr - r) / np.where(np.abs(drds) > 1e-3, drds, 1e-3), s)
    return F3.helix(p, s)


def residuals(p, hits, barrel, D, L):
    """whitened 2-vector per hit: L^-1 D (hit - prediction)"""
    d = np.einsum("nai,ni->na", D, hits - predict(p, hits, barrel))
    return np.linalg.solve(L, d[..., None])[..., 0]


def step(p, hits, barrel, D, L):
    r0 = residuals(p, hits, barrel, D, L).ravel()
    h = np.array([1e-7, 1e-6, 1e-5, 1e-5, 1e-6])
    J = np.stack([(residuals(p + h * e, hits, barrel, D, L).ravel() - r0) / hi for e, hi in zip(np.eye(5), h)], 1)
    return p - np.linalg.solve(J.T @ J, J.T @ r0)  # Gauss-Newton, J = d residual / d p


def fit_odr(hits, C, p0, n_steps, removal):
    """fixed-step Gauss-Newton on fits.py's W model (hits ordered along the track)"""
    A, _ = FT.whiteners(C)
    seed_s = np.cumsum(np.linalg.norm(np.diff(np.r_[F3.helix(p0, np.zeros(1)), hits][:, :2], axis=0), axis=1))  # transverse arc lengths (chords)
    s = np.diff(np.r_[0.0, seed_s])
    q = np.r_[p0, s]
    res = lambda q, H, A_: np.einsum("nij,nj->ni", A_, H - FT.traj(q[:5], q[5:], np.zeros((0, 2))))

    def gn(q, H, A_):
        r0 = res(q, H, A_).ravel()
        h = np.r_[1e-7, 1e-6, 1e-5, 1e-5, 1e-6, np.full(len(H), 1e-5)]
        J = np.stack([(res(q + hi * e, H, A_).ravel() - r0) / hi for e, hi in zip(np.eye(len(q)), h)], 1)
        JTJ = J.T @ J
        return q - np.linalg.solve(JTJ + 1e-12 * np.diag(np.diag(JTJ)), J.T @ r0)

    for _ in range(n_steps):
        q = gn(q, hits, A)
    if removal and len(hits) >= 5:
        chi = (res(q, hits, A) ** 2).sum(1)
        i = int(np.argmax(chi))
        if chi[i] > CUT:
            keep = np.arange(len(hits)) != i
            s_new = np.diff(np.r_[0.0, np.cumsum(q[5:])[keep]])  # arc lengths of the kept hits
            q = gn(np.r_[q[:5], s_new], hits[keep], A[keep])
    return q[:5]


def fit(hits, C, seed, n_steps, removal):
    barrel, D, V = project(hits, C)
    L = np.linalg.cholesky(V)
    p = seed.copy()
    for _ in range(n_steps):
        p = step(p, hits, barrel, D, L)
    if removal and len(hits) >= 5:
        chi = (residuals(p, hits, barrel, D, L) ** 2).sum(1)
        i = int(np.argmax(chi))
        if chi[i] > CUT:
            keep = np.arange(len(hits)) != i
            p = step(p, hits[keep], barrel[keep], D[keep], L[keep])
    return p


def seed(hits):
    """FastFit's own algebra: Kasa circle, equal-weight z(s) line, as a perigee helix"""
    a, b, c = np.linalg.lstsq(np.column_stack([hits[:, 0], hits[:, 1], np.ones(len(hits))]), -(hits[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc = -a / 2, -b / 2
    R = np.sqrt(xc * xc + yc * yc - c)
    dz, tanl, s = F3.zline(hits, xc, yc, R)
    return F3.to_perigee(hits, xc, yc, R, dz, tanl, s)


def one(job):
    row, truth, delta, mirror, cov, radl, up, upcov = job
    slots = [k for k, g in enumerate(GROUPS) if row[g["mask"]] > 0.5]
    hits = np.array([[row[GROUPS[k]["x"]], row[GROUPS[k]["y"]], row[GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    us = [k for k in slots if up[k, 0] != -999]
    both = np.r_[hits, up[us]]
    C = np.array([FT.cov3(c) for c in np.r_[cov[slots], upcov[us].reshape(-1, 6)]])
    if delta:
        both = hs.repropagate(both, np.array(truth, dtype=np.float64), delta)[0]
    lower, Cl = both[:len(slots)], C[:len(slots)]
    ff = FT.fit_helix_xyz_pca_linearized(lower).astype(np.float64)
    out = np.full((2, len(VARIANTS), 5), np.nan)
    for j, (H, CH) in enumerate(((lower, Cl), (both, C))):
        o = np.argsort(np.linalg.norm(H, axis=1))  # along the track
        H, CH = H[o], CH[o]
        p0 = seed(lower)  # the seed always from the lower hits, as FastFit
        for v, (n, rem, model) in enumerate(SPEC):
            try:
                p = (fit_odr if model == "odr" else fit)(H, CH, p0, n, rem)
                out[j, v] = FT.offsets(F3.params(H, *F3.from_perigee(p)), ff)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                pass
    return out


def check():
    """exact helices (barrel and disk hits), seed off by ~1%: 3 steps recover the generating d0, z0 to < 1 um"""
    rng = np.random.default_rng(0)
    for _ in range(30):
        p = np.array([rng.choice([-1, 1]) / rng.uniform(500, 2e4), rng.uniform(-np.pi, np.pi), rng.uniform(-0.2, 0.2), rng.uniform(-10, 10),
                      rng.choice([rng.uniform(-0.8, 0.8), rng.uniform(2, 4)])])
        s = np.sort(rng.uniform(25, 110, 6)) if abs(p[4]) < 1 else np.sort(rng.uniform(140, 260, 6)) / abs(p[4])
        hits = F3.helix(p, s)
        C = np.repeat((1e-3 ** 2 * np.eye(3))[None], 6, 0)
        for f in (fit, fit_odr):
            q = f(hits, C, p * (1 + 0.01 * rng.normal(size=5)) + [0, 0, 1e-3, 1e-2, 0], 3, False)
            assert abs(q[2] - p[2]) < 1e-4 and abs(q[3] - p[3]) < 1e-4, (f.__name__, p, q)
    print("check ok")


def main():
    if "--check" in __import__("sys").argv:
        return check()
    U = np.load(HERE.parent / "stubs" / "upper_hits.npz")
    R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    up, upcov = U["reco"][nh >= 3], U["cov"][nh >= 3]
    snn = FT.D.module("snn_train", HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    T = FT.module("fc_train", FT.FC / "train.py")
    s68 = lambda v: float(np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2)
    res = {"cost": {}}
    for hits_per_track, lab in ((6, "lower"), (12, "both")):
        per_step = MULS_PER_HIT * hits_per_track + MULS_SOLVE
        res["cost"][lab] = {v: math.ceil(per_step * (n + (1 if rem else 0)) * N_TRK / CYCLES) for v, (n, rem, _) in zip(VARIANTS, SPEC)}
    for name, J in FT.jobs(["test_prompt", "test_disp"]).items():
        with Pool(int(os.environ.get("RS_PROCS", 60))) as pool:
            new = np.array(pool.map(one, [j + (up[i], upcov[i]) for j, i in zip(J, va)], chunksize=32))
        d = dict(np.load(FT.D.DATA / f"{name}.npz"))
        b = d["eta"] < 0.9
        res[name] = {}
        print(f"{name}: failed {int(np.isnan(new).any((1, 2, 3)).sum())}", flush=True)
        for i, t in enumerate(T.TARGETS):
            y, base = T.target(d, t), (1e4 * d["X"][:, 3] if t == "d0" else 0.0)
            res[name][t] = {}
            for j, lab in enumerate(("lower", "both")):
                for v, var in enumerate(VARIANTS):
                    o = new[:, j, v, i]
                    ok = ~np.isnan(o)
                    e = 100 * ((1 + y / 100) / (1 + o / 100) - 1) if t == "pt" else (base + o - y) * (1e-3 if t == "phi" else 1.0)
                    res[name][t][f"{lab}, {var}"] = dict(all=s68(e[ok]), barrel=s68(e[ok & b]), failed=int((~ok).sum()))
            print(f"  {t:4s} " + " | ".join(f"{k} {r['all']:.3g} ({r['barrel']:.3g})" for k, r in res[name][t].items()), flush=True)
    (HERE / "lin.json").write_text(json.dumps(res, indent=1))
    print("cost (DSP, rough):", res["cost"])


if __name__ == "__main__":
    main()
