"""Split (r-phi then r-z) vs joint 3D helix fit on the outer-tracker truth hits.
  fastfit : FastFit as deployed: Kasa algebraic circle in x-y, then a line z(s) with s the arc length on that circle
  split   : the same two steps, but a geometric (orthogonal-distance) circle; isolates Kasa vs geometric
  joint   : one 3D orthogonal-distance helix fit: 5 helix parameters + one arc length per hit, residual = hit - helix(s_i)
            in x, y, z with equal weights (truth hits carry no measurement error, the scatter is multiple scattering,
            which is about equal in r-phi and r-z). The circle may now tilt to lower the z residuals: that coupling is
            exactly what the split fit ignores.
joint - split = the effect of ignoring the r-phi / r-z correlation; split - fastfit = Kasa bias.
Test tracks (12,126, rng-42 split), prompt and the +-2 mm displaced copies (same deltas as the NN tests).
Writes results/fits_{prompt,disp}.npz (params [N,3 methods,5], c eta phi d0 z0, raw frame, cm/rad).

Run from outerML (torch venv; self-check with --check):
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../SimToRecoDL/venv/bin/python hls4ml/split-vs-3d/fit3d.py [--check]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from pipeline import build_hit_groups
from pipeline_full import (PCA_C_TO_R_INV, _estimate_s_pca, _infer_pca_c_sign, _signed_arc_lengths,
                           fit_helix_xyz_pca_linearized, wrap_angle_np)

HERE = Path(__file__).resolve().parent
METHODS = ("fastfit", "split", "joint")


def zline(hits, xc, yc, R):
    """FastFit's r-z step on a given circle: z = dz + tan(lambda) * s, s = signed arc length from the PCA."""
    s, unwrapped, flip = _signed_arc_lengths(hits[:, 0], hits[:, 1], xc, yc, R)
    s = s - _estimate_s_pca(xc, yc, R, unwrapped, flip)
    dz, tanl = np.linalg.lstsq(np.column_stack([np.ones_like(s), s]), hits[:, 2], rcond=None)[0]
    return dz, tanl, s


def params(hits, xc, yc, R, dz, tanl):
    """[c, eta, phi, d0, z0] in FastFit's conventions (pipeline_full.fit_helix_xyz_pca_linearized)."""
    sign = _infer_pca_c_sign(hits[:, :2], xc, yc)
    phi, d0 = np.arctan2(xc, -yc), R - np.hypot(xc, yc)
    if sign < 0:
        phi, d0 = phi + np.pi, -d0
    return np.array([sign / (PCA_C_TO_R_INV * R), np.arcsinh(tanl), wrap_angle_np(np.array([phi]))[0], d0, dz])


def geo_circle(xy, xc, yc, R):
    f = lambda p: np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1]) - p[2]
    return least_squares(f, [xc, yc, R], method="lm", xtol=1e-15, ftol=1e-15).x


def helix(p, s):
    """Perigee form, smooth at kappa -> 0: p = (kappa, phi0, d, z0, tanl); PCA at d*(sin phi0, -cos phi0), direction phi0."""
    k, f0, d, z0, tl = p
    chord = 2 * np.sin(k * s / 2) / k
    return np.stack([d * np.sin(f0) + chord * np.cos(f0 + k * s / 2), -d * np.cos(f0) + chord * np.sin(f0 + k * s / 2), z0 + tl * s], 1)


def to_perigee(hits, xc, yc, R, dz, tanl, s):
    c = np.array([xc, yc])
    p0 = c - R * c / np.linalg.norm(c)
    t = np.array([-(p0 - c)[1], (p0 - c)[0]]) / R  # tangent, then orient along the hits
    t = t if t @ (hits[:, :2].mean(0) - p0) > 0 else -t
    f0 = np.arctan2(t[1], t[0])
    k = (1 if t[0] * (c - p0)[1] - t[1] * (c - p0)[0] > 0 else -1) / R  # centre on the left of the direction: kappa > 0
    return np.array([k, f0, p0 @ [np.sin(f0), -np.cos(f0)], dz, tanl])


def from_perigee(p):
    k, f0, d = p[:3]
    c = d * np.array([np.sin(f0), -np.cos(f0)]) + np.array([-np.sin(f0), np.cos(f0)]) / k
    return c[0], c[1], 1 / abs(k), p[3], p[4]


def joint_fit(hits, xc, yc, R, dz, tanl, s):
    n = len(hits)
    res = lambda q: (hits - helix(q[:5], q[5:])).ravel()
    q = least_squares(res, np.r_[to_perigee(hits, xc, yc, R, dz, tanl, s), s], method="lm", xtol=1e-15, ftol=1e-15,
                      x_scale=np.r_[1e-4, 1e-3, 1e-3, 1e-3, 1e-3, np.full(n, 1.0)]).x
    return from_perigee(q[:5])


def fit_all(hits):
    try:
        ff = fit_helix_xyz_pca_linearized(hits).astype(float)
        # Kasa circle as FastFit has it, for the seeds
        A = np.column_stack([hits[:, 0], hits[:, 1], np.ones(len(hits))])
        a, b, c = np.linalg.lstsq(A, -(hits[:, :2] ** 2).sum(1), rcond=None)[0]
        xc, yc, R = geo_circle(hits[:, :2], -a / 2, -b / 2, np.sqrt(a * a / 4 + b * b / 4 - c))
        dz, tanl, s = zline(hits, xc, yc, R)
        split = params(hits, xc, yc, R, dz, tanl)
        joint = params(hits, *joint_fit(hits, xc, yc, R, dz, tanl, s))
        return np.stack([ff, split, joint])
    except (ValueError, np.linalg.LinAlgError):
        return np.full((3, 5), np.nan)


def track_hits(x_hits):
    groups = build_hit_groups()
    return [np.array([[r[g["x"]], r[g["y"]], r[g["z"]]] for g in groups if r[g["mask"]] > 0.5], dtype=float) for r in x_hits]


def check():
    """Exact helices: all three fits give the generating parameters; the joint seed reproduces the split residuals."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = np.array([rng.choice([-1, 1]) / rng.uniform(200, 2e4), rng.uniform(-np.pi, np.pi), rng.uniform(-0.2, 0.2),
                      rng.uniform(-10, 10), rng.uniform(-6, 6)])
        s = np.sort(rng.uniform(20, 110, rng.integers(3, 8)))
        hits = helix(p, s)
        want = params(hits, *from_perigee(p))
        got = fit_all(hits)
        err = np.abs(got - want) * [1e3, 1e5, 1e5, 1e4, 1e4]  # c 1e-3/GeV, eta/phi 1e-5 (FastFit is float32), d0/z0 um
        assert np.all(err < 0.1), (p, got, want)
        xc, yc, R = from_perigee(p)[:3]
        dz, tanl, s2 = zline(hits, xc, yc, R)
        assert np.allclose(s2, s, atol=1e-6) and np.allclose(helix(to_perigee(hits, xc, yc, R, dz, tanl, s2), s2), hits, atol=1e-7)
    print("check ok: 200 exact helices recovered by fastfit, split and joint; perigee round trip exact")


def main():
    from train import CSV, load
    from hitfeat import raw_hits
    from displace import shift_hits
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    raw = raw_hits(CSV).astype(np.float64)
    for tag, disp in (("prompt", 0), ("disp", 2000)):
        a, _, va, _ = load("direct", "ff_only", cols=[3], displace=disp)
        assert len(raw) == a["n_used"]
        x = shift_hits(raw, a["y_truth_raw"], a["delta_um"] * 1e-4) if disp else raw  # as trackfeat.load_features
        with Pool() as pool:
            fits = np.array(pool.map(fit_all, track_hits(x[va]), chunksize=64))
        np.savez_compressed(out / f"fits_{tag}.npz", fits=fits, truth=a["y_truth_raw"][va], pt=a["pt_gev"][va], eta=a["abs_eta"][va],
                            ff_cached=a["fast_fit_raw"][va])
        print(tag, "failed fits", int(np.isnan(fits).any((1, 2)).sum()), "of", len(fits),
              "| refit FastFit vs cached, max |d0| diff um", np.nanmax(np.abs(fits[:, 0, 3] - a["fast_fit_raw"][va, 3])) * 1e4)


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
