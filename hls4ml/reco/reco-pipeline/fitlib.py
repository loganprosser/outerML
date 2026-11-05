"""Fits for the reco pipeline (the parts of reco-study/fits.py and lin.py that the pipeline uses, without their dataset plumbing).
  fastfit(hits)          : FastFit as deployed (small-NN/pipeline_full), [c, eta, phi, d0, z0] in its conventions
  robust(hits, C)        : the FPGA recipe of reco-study/lin.py: from the FastFit algebra (Kasa circle + equal-weight z line), 2 Gauss-Newton
                           steps of the hit-error-weighted orthogonal-distance helix fit (each 3D residual whitened with the hit's error
                           matrix), drop the hit with the largest chi2 if above CUT (>= 5 hits), 1 more step
  stub_points(...)       : a stub as two fit points: its lower cluster, and the point on the upper sensor where the quantised bend puts it
Hits are ordered along the track (distance from the origin) before fitting.
"""
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fit3d", HERE.parents[1] / "split-vs-3d" / "fit3d.py")
F3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F3)  # helix, perigee conversions, FastFit-convention params (imports small-NN pipeline modules)
from pipeline_full import fit_helix_xyz_pca_linearized  # noqa: E402

EPS = (5e-4) ** 2  # cm^2, keeps the plane constraint finite
CUT = 11.0


def cov3(c):
    xx, xy, yy, zz, yz, zx = c
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])


def whiteners(C):
    lam, U = np.linalg.eigh(C + EPS * np.eye(3))
    return (U / np.sqrt(np.maximum(lam, EPS))[:, None, :]).transpose(0, 2, 1)


def traj(p, ds):
    """helix points after transverse arc-length steps ds from the PCA of perigee p = (kappa, phi0, d, z0, tanl)"""
    s = np.cumsum(ds)
    return F3.helix(p, s)


def fastfit(hits):
    return fit_helix_xyz_pca_linearized(hits).astype(np.float64)


def seed(hits):
    a, b, c = np.linalg.lstsq(np.column_stack([hits[:, 0], hits[:, 1], np.ones(len(hits))]), -(hits[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc = -a / 2, -b / 2
    R = np.sqrt(xc * xc + yc * yc - c)
    dz, tanl, s = F3.zline(hits, xc, yc, R)
    return F3.to_perigee(hits, xc, yc, R, dz, tanl, s)


def robust(hits, C, steps=2, removal=True):
    """-> ([c, eta, phi, d0, z0], chi2 / ndf, dropped hit index or -1)"""
    o = np.argsort(np.linalg.norm(hits, axis=1))
    hits, C = hits[o], C[o]
    A = whiteners(C)
    p0 = seed(hits)
    ds = np.diff(np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.r_[F3.helix(p0, np.zeros(1)), hits][:, :2], axis=0), axis=1))])
    q = np.r_[p0, ds]
    res = lambda q, H, A_: np.einsum("nij,nj->ni", A_, H - traj(q[:5], q[5:]))

    def gn(q, H, A_):
        r0 = res(q, H, A_).ravel()
        h = np.r_[1e-7, 1e-6, 1e-5, 1e-5, 1e-6, np.full(len(H), 1e-5)]
        J = np.stack([(res(q + hi * e, H, A_).ravel() - r0) / hi for e, hi in zip(np.eye(len(q)), h)], 1)
        JTJ = J.T @ J
        return q - np.linalg.solve(JTJ + 1e-12 * np.diag(np.diag(JTJ)), J.T @ r0)

    for _ in range(steps):
        q = gn(q, hits, A)
    keep, dropped = np.ones(len(hits), bool), -1
    if removal and len(hits) >= 5:
        chi = (res(q, hits, A) ** 2).sum(1)
        i = int(np.argmax(chi))
        if chi[i] > CUT:
            keep[i], dropped = False, int(o[i])
            q = gn(np.r_[q[:5], np.diff(np.r_[0.0, np.cumsum(q[5:])[keep]])], hits[keep], A[keep])
    chi2 = float((res(q, hits[keep], A[keep]) ** 2).sum())
    return F3.params(hits, *F3.from_perigee(q[:5])), chi2 / max(2 * keep.sum() - 5, 1), dropped


def stub_points(P, Q, C_lo, C_up, bend_q, pitch):
    """stub -> (lower cluster point, upper point from the quantised bend) and their error matrices. The upper point is where a straight line
    from the origin through the lower cluster crosses the upper sensor (as stubs/build.py), moved by the quantised bend along the measuring
    direction; its error matrix is the upper cluster's plus the quantisation variance (half-pitch step) along that direction."""
    lam, V = np.linalg.eigh(C_lo)
    n, u = V[:, 0], V[:, 1]
    E = P * (Q @ n) / (P @ n)
    sgn = np.sign(P[0] * u[1] - P[1] * u[0])
    U = E + u * sgn * bend_q * 1e-4
    step = pitch / 2 * 1e-4
    return np.array([P, U]), np.array([C_lo, C_up + np.outer(u, u) * step * step / 12])
