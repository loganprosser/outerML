"""Box-intersection core: W fit that also returns the tangent at each hit, the cell-interval intersection of two hits, and the pseudo-measurement."""
import importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fits", HERE.parent / "reco-study" / "fits.py")
fits = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fits)
F3 = fits.F3


def wfit_tangent(hits, C):
    """fits.fit_wg's W step (same start, scaling, tolerances), but returns (params in FastFit conventions, unit tangent per hit)"""
    A, _ = fits.whiteners(C)
    n = len(hits)
    a, b, c = np.linalg.lstsq(np.column_stack([hits[:, 0], hits[:, 1], np.ones(n)]), -(hits[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc, R = F3.geo_circle(hits[:, :2], -a / 2, -b / 2, np.sqrt(a * a / 4 + b * b / 4 - c))
    dz, tanl, s = F3.zline(hits, xc, yc, R)
    p0 = F3.to_perigee(hits, xc, yc, R, dz, tanl, s)
    ds0 = np.diff(np.r_[0.0, s])
    white = lambda pts: np.einsum("nij,nj->ni", A, hits - pts).ravel()
    scale = np.r_[1e-4, 1e-3, 1e-3, 1e-3, 1e-3, np.full(n, 1.0)]
    w = least_squares(lambda q: white(fits.traj(q[:5], q[5:], np.zeros((0, 2)))), np.r_[p0, ds0], method="lm", x_scale=scale, xtol=1e-12, ftol=1e-12)
    k, f0, _, _, tl = w.x[:5]
    phi = f0 + k * np.cumsum(w.x[5:])
    t = np.stack([np.cos(phi), np.sin(phi), np.full(n, tl)], 1)
    return F3.params(hits, *F3.from_perigee(w.x[:5])), t / np.linalg.norm(t, axis=1)[:, None]


def interval(hi_, ui, ni, Li, hj, uj, nj, Lj, t):
    """Crossing offset a (along hit i's long axis u_i, from h_i) allowed by both cells. The crossing on plane i is Q = h_i + a u_i; the track
    reaches plane j after a path D along t, n_j.(Q + D t - h_j) = 0; cell j needs |u_j.(Q + D t - h_j)| <= L_j/2. Linear in a. -> lo, hi (hi < lo: empty), and a_j = the offset that puts the crossing at the centre of cell j (nan if the cells are parallel) and beta = d(c_j)/da (1 for parallel same-direction cells)"""
    d = hi_ - hj
    nt = nj @ t
    D0, D1 = -(nj @ d) / nt, -(nj @ ui) / nt  # D = D0 + D1 a
    alpha = uj @ d + D0 * (uj @ t)
    beta = uj @ ui + D1 * (uj @ t)
    lo, hi = -Li / 2, Li / 2
    if abs(beta) < 1e-9:
        return (lo, hi, np.nan, 0.0) if abs(alpha) <= Lj / 2 else (1.0, -1.0, np.nan, 0.0)
    x1, x2 = (-Lj / 2 - alpha) / beta, (Lj / 2 - alpha) / beta
    return max(lo, min(x1, x2)), min(hi, max(x1, x2)), -alpha / beta, beta
