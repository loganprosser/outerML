"""Fits for the reco-improve study, built on reco-study's models (fits.py W, fits2.py R2, lin.py's FPGA recipe):
  wfit   : W, the hit-error-weighted helix (each 3D residual whitened with the hit's error matrix, one arc length per hit), optionally
           with the beam line as one more measurement (perigee d0 = 0 +- BS); returns the predicted 1 sigma of each parameter
           from the fit's own covariance, (J^T J)^-1 marginalised over the arc lengths and propagated to FastFit's conventions
  robust : R2's rule: refit without the hit whose removal lowers chi2 by more than CUT (with >= 5 hits, if chi2 > CUT)
  choose : one cluster per (sensor, slot) where a simhit made several: the combination with the lowest W chi2 (as a track
           fitter would choose), or the cluster nearest the simhit (oracle: what a perfect choice gives)
  fpga   : lin.py's fixed recipe, 2 Gauss-Newton steps + removal + 1 step from FastFit's seed
Parameters [c, eta, phi, d0, z0] in FastFit's conventions; predicted sigma in target order (d0, z0, phi, pt, eta) and the units of
evaluate.py (d0, z0 um; phi mrad; pT %; eta 1e-4).
"""
import itertools

import numpy as np
from scipy.optimize import least_squares

import extras as X
import fits as FT
import lin as L

F3 = FT.F3
CUT, BS, MAX_COMBOS = X.CUT, 1e-3, 64  # chi2 drop for a removal (reco-study); beam-line width 10 um (sim beam spot 5-11 um)
SCALE5 = np.array([1e-4, 1e-3, 1e-3, 1e-3, 1e-3])  # kappa, phi0, d, z0, tanl (as fits.fit_wg)
STEP5 = np.array([1e-9, 1e-8, 1e-7, 1e-7, 1e-8])


def params(hits, q):
    return F3.params(hits, *F3.from_perigee(q))


def dparams(hits, q, e, h):
    d = params(hits, q + h * e) - params(hits, q - h * e)
    d[2] = (d[2] + np.pi) % (2 * np.pi) - np.pi  # phi across the +-pi seam
    return d / (2 * h)


def sigma(hits, q, cov):
    """predicted 1 sigma (d0, z0, phi, pt, eta) from the perigee covariance"""
    G = np.stack([dparams(hits, q, e, h) for e, h in zip(np.eye(5), STEP5)], 1)
    s = np.sqrt(np.maximum(np.diag(G @ cov @ G.T), 0))  # c, eta, phi, d0, z0
    c = params(hits, q)[0]
    return np.array([1e4 * s[3], 1e4 * s[4], 1e3 * s[2], 100 * s[0] / abs(c), 1e4 * s[1]])


def _w(hits, C, bs=None):
    """the W least-squares fit (fits.fit_wg) -> scipy result (perigee + arc lengths), x scale, whiteners"""
    A, _ = FT.whiteners(C)
    n = len(hits)
    a, b, c = np.linalg.lstsq(np.column_stack([hits[:, 0], hits[:, 1], np.ones(n)]), -(hits[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc, R = F3.geo_circle(hits[:, :2], -a / 2, -b / 2, np.sqrt(a * a / 4 + b * b / 4 - c))
    dz, tanl, s = F3.zline(hits, xc, yc, R)
    q0 = np.r_[F3.to_perigee(hits, xc, yc, R, dz, tanl, s), np.diff(np.r_[0.0, s])]
    white = lambda q: np.einsum("nij,nj->ni", A, hits - FT.traj(q[:5], q[5:], np.zeros((0, 2)))).ravel()
    res = white if bs is None else (lambda q: np.r_[white(q), q[2] / bs])
    S = np.r_[SCALE5, np.ones(n)]
    return least_squares(res, q0, method="lm", x_scale=S, xtol=1e-12, ftol=1e-12), S, A


def gfit(hits, C, radl, bs=None):
    """G of fits.fit_wg (MAT = 1): W + two scattering angles after every hit but the last, each with a Highland prior from ph2_radL,
    optionally with the beam line (on the perigee, i.e. before the first kink) -> params, chi2 (with the kink priors)"""
    w, S, A = _w(hits, C)
    n, q = len(hits), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = FT.theta0(radl[:-1], hits[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4])
    white = lambda x: np.einsum("nij,nj->ni", A, hits - FT.traj(x[:5], x[5:5 + n], x[5 + n:].reshape(-1, 2))).ravel()
    res = lambda x: np.r_[white(x), x[5 + n:] / np.repeat(th, 2)] if bs is None else \
        np.r_[white(x), x[5 + n:] / np.repeat(th, 2), x[2] / bs]
    g = least_squares(res, np.r_[q, np.zeros(2 * (n - 1))], method="lm", x_scale=np.r_[S, np.repeat(th, 2)], xtol=1e-12, ftol=1e-12)
    return params(hits, g.x[:5]), 2 * g.cost


def wfit(hits, C, bs=None):
    """-> params, chi2, ndf, predicted sigma; hits ordered along the track"""
    w, S, _ = _w(hits, C, bs)
    n = len(hits)
    JS = w.jac * S
    cov = (S[:, None] * np.linalg.pinv(JS.T @ JS) * S[None, :])[:5, :5]
    return params(hits, w.x[:5]), 2 * w.cost, max(2 * n - 5 + (bs is not None), 1), sigma(hits, w.x[:5], cov)


def robust(hits, C, bs=None, out=None):
    """R2: -> wfit output + (dropped hit index or -1); out: wfit(hits, C, bs) if already done"""
    out = wfit(hits, C, bs) if out is None else out
    if out[1] > CUT and len(hits) >= 5:
        loo = [wfit(np.delete(hits, i, 0), np.delete(C, i, 0), bs) for i in range(len(hits))]
        i = int(np.argmin([o[1] for o in loo]))
        if out[1] - loo[i][1] > CUT:
            return loo[i] + (i,)
    return out + (-1,)


def choose(cands, covs, sims=None):
    """one candidate index per entry (cands: list of [k, 3] arrays). sims given: the nearest to the simhit in the candidate's own
    error metric (oracle); else the combination with the lowest W chi2 over the ambiguous entries"""
    if sims is not None:
        pick = []
        for P, Cv, s in zip(cands, covs, sims):
            if len(P) < 2 or np.isnan(s).any():
                pick.append(0)
                continue
            d = P - s
            pick.append(int(np.argmin([r @ np.linalg.solve(c + FT.EPS * np.eye(3), r) for r, c in zip(d, Cv)])))
        return pick
    amb = [i for i, P in enumerate(cands) if len(P) > 1]
    if not amb:
        return [0] * len(cands)
    k = [len(cands[i]) for i in amb]
    while np.prod(k) > MAX_COMBOS:  # ponytail: truncate the widest entry; > 64 combinations never seen in the muon sample
        k[int(np.argmax(k))] -= 1
    best, pick = np.inf, None
    for combo in itertools.product(*[range(j) for j in k]):
        sel = [0] * len(cands)
        for i, j in zip(amb, combo):
            sel[i] = j
        H, Cv = ordered(cands, covs, sel)
        try:
            chi = wfit(H, Cv)[1]
        except (ValueError, np.linalg.LinAlgError):
            continue
        if chi < best:
            best, pick = chi, sel
    return pick if pick is not None else [0] * len(cands)


def ordered(cands, covs, sel):
    """the chosen hits (and 3x3 error matrices) ordered along the track"""
    H = np.array([P[j] for P, j in zip(cands, sel)])
    Cv = np.array([c[j] for c, j in zip(covs, sel)])
    o = np.argsort(np.linalg.norm(H, axis=1))
    return H[o], Cv[o]


def fpga(hits, C, lower):
    """lin.py: 2 steps + removal + 1 step from the seed on the lower hits -> params"""
    return params(hits, L.fit_odr(hits, C, L.seed(lower), 2, True))
