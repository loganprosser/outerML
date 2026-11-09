"""Is the Gaussian floor a floor for z0? Along a strip or macro-pixel the hit error is a box (uniform over the module's long side:
reco-improve's hit pulls give a 1 sigma width (P84.13 - P15.87)/2 of 1.15-1.19 and an rms of 1.0 on that axis, as a box does), and with box errors the
best estimator is not least squares. Here, on the prompt muon test tracks and the first clusters the file links, the posterior mean
of z0 under the box model (flat prior over a (tan lambda, z0) grid around the W fit) against the W least-squares fit on the same hits.
  each hit: its true point lies on the segment cluster +- h u (u the long error axis, h = sqrt(3 lambda_long)), blurred by a Gaussian
  sg (the precise axis and scattering, set per pT range) and with a 1e-4 outlier floor; in the (s, z) plane of the W fit's helix the
  likelihood of a hit = probability that the track crosses its cell, P = Phi((z0 - lo) / sg) - Phi((z0 - hi) / sg); the
  segment gives z0 in [z - t s - h |u_z - t u_s|, z - t s + h |u_z - t u_s|] at slope t = dz/ds.
Writes zbox.npz (per track: pT, eta, W and box z0 error [um], W predicted sigma) and prints 1 sigma resolutions.

Run on lnx4555 from outerML (environment as reco-improve/run.sh):  ../venv/bin/python hls4ml/reco/reco-limits/zbox.py
"""
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import ndtr

import evaluate as A
import fitlib as FL
import fits as FT
import run_fits as R

HERE = Path(__file__).resolve().parent
NT, NZ, K = 81, 161, 6.0  # grid points in tan lambda and z0, half-range in units of the W fit's predicted sigma
EPS_OUT = 1e-4  # probability that a cluster is unrelated to the track (keeps one wrong cluster from emptying the posterior)


def sg_um(pt):
    return 50.0 if pt >= 30 else 150.0  # ponytail: one blur per pT range; a per-hit scattering model if the 10-30 GeV row matters


def one(job):
    cand, truth, mirror = job[0], np.array(job[4], dtype=np.float64), job[6]
    if mirror:
        truth[[1, 4]] *= -1
    P, Cv, _, _, _, _, _ = R.prepare(job)
    H = np.array([p[0] for p in P])
    C = np.array([c[0] for c in Cv])
    o = np.argsort(np.linalg.norm(H, axis=1))
    H, C = H[o], C[o]
    try:
        p, _, _, sig = FL.wfit(H, C)
    except (ValueError, np.linalg.LinAlgError):
        return np.full(4, np.nan)
    w, _, _ = FL._w(H, C)
    k, f0, d, z0w, tl = w.x[:5]
    # transverse arc length of each hit from the perigee point along the fitted circle
    s = np.cumsum(w.x[5:])
    lam, U = np.linalg.eigh(C + FT.EPS * np.eye(3))
    u, h = U[:, :, 2], np.sqrt(3 * lam[:, 2])
    phi_dir = f0 + k * s  # track direction at each hit
    u_s = u[:, 0] * np.cos(phi_dir) + u[:, 1] * np.sin(phi_dir)
    sz, st = 1e-4 * sig[1], np.cosh(p[1]) * 1e-4 * sig[4]  # predicted sigma of z0 [cm] and of tan lambda
    T = tl + np.linspace(-K, K, NT) * st
    Z = z0w + np.linspace(-K, K, NZ) * sz
    sgc = 1e-4 * sg_um(1 / abs(truth[0]) if truth[0] else 1e3)
    logL = np.zeros((NT, NZ))
    for zi, si, uz, us, hi in zip(H[:, 2], s, u[:, 2], u_s, h):
        c = zi - T * si
        hw = hi * np.abs(uz - T * us)
        box = ndtr((Z[None] - (c - hw)[:, None]) / sgc) - ndtr((Z[None] - (c + hw)[:, None]) / sgc)
        logL += np.log((1 - EPS_OUT) * box + EPS_OUT)
    post = np.exp(logL - logL.max())
    zb = (post.sum(0) @ Z) / post.sum()
    return np.array([1e4 * (z0w - truth[4]), 1e4 * (zb - truth[4]), sig[1], float(post.sum(0)[[0, -1]].max() / post.sum(0).max())])


def main():
    jobs, sel, _ = R.mu_jobs(("test_prompt",))["test_prompt"]
    d = dict(np.load(Path(A.FC) / "data_reco" / "test_prompt.npz"))
    with Pool(int(os.environ.get("RL_PROCS", 48))) as pool:
        out = np.array(pool.map(one, jobs, chunksize=16))
    pt, eta = d["pt"], np.abs(d["eta"])
    np.savez_compressed(HERE / "zbox.npz", pt=pt, eta=d["eta"], w=out[:, 0], box=out[:, 1], sigma_w=out[:, 2], edge=out[:, 3])
    ok = np.isfinite(out[:, 1])
    print(f"tracks {len(out):,}, failed {(~ok).sum()}, posterior touching the grid edge (> 1% of peak) {np.mean(out[ok, 3] > 0.01):.2%}")
    print("z0 1 sigma resolution [um]: W least squares | box posterior mean | W predicted (one Gaussian draw per track)")
    rng = np.random.default_rng(0)
    for lab, m in (("all", ok), ("barrel", ok & (eta < 0.9)), ("endcap", ok & (eta >= 0.9)), ("pT 10-30", ok & (pt >= 10) & (pt < 30)),
                   ("pT >= 30", ok & (pt >= 30)), ("pT >= 30 barrel", ok & (pt >= 30) & (eta < 0.9)), ("pT >= 30 endcap", ok & (pt >= 30) & (eta >= 0.9)),
                   ("pT >= 100", ok & (pt >= 100))):
        print(f"  {lab:16s} n={m.sum():5d}  {A.s68(out[m, 0]):7.0f} | {A.s68(out[m, 1]):7.0f} | {A.s68(rng.normal(size=m.sum()) * out[m, 2]):7.0f}")


if __name__ == "__main__":
    main()
