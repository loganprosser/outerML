"""box: kf-holistic final fit (bend pseudo-hit, Highland kinks, pre-first-stub kink 0.08 x/X0 at 8 cm, beam line) with a flat-top (box) along-strip likelihood.
Row 0 = the Gaussian final fit (reproduces kf-holistic 'P2 pre-kink 0.08 at 8cm' exactly).  A flat-top likelihood has a flat maximum, so the maximum-likelihood point is not a good
estimate (the LM-MAP variants of the first attempt were worse than the Gaussian fit); the posterior mean is.  It is computed by importance sampling around the Gaussian solution:
the posterior is exp(-chi2 of everything but the along-strip terms / 2) x prod over real hits of box(z_i), z_i = whitened along-strip residual (units of sigma_v = length/sqrt12; a
box of full length L is |z| <= sqrt3).  Proposal: the Gaussian posterior N(v_hat, (J^T J)^-1) of the final fit (all nuisances: arc lengths, kinks, pre-kink).  The along residuals are linearised
in v (J of the LM solution); weights = prod box(z_i) exp(z_i^2/2).  Estimate = v_hat + weighted mean of the sampled shifts, then FL.params.
Pseudo-hits (radl 0, along sigma 10 cm) keep the Gaussian.
spec: dict(w = box width scale (1 = length/sqrt12 box), eps = edge softness [sigma_v] (box convolved with a Gaussian of width eps; 0 = hard), n = samples)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

import common as K
import fitlib as FL
import fits as FT

R3 = np.sqrt(3.0)
NS = 4000


def log_box(z, w, eps):
    h = R3 * w
    if eps <= 0:
        return np.where(np.abs(z) <= h, 0.0, -np.inf)
    return np.log(np.maximum(ndtr((h - z) / eps) - ndtr((-h - z) / eps), 1e-300))


def box_mean(x, J, r0, real, spec, rng_seed=1):
    """posterior-mean shift of v under the box likelihood (see module doc) -> v_mean, effective sample size"""
    n3 = len(r0)
    rows = np.flatnonzero(real) * 3 + 2
    cov = np.linalg.inv(J.T @ J)
    Lc = np.linalg.cholesky(cov + 1e-30 * np.eye(len(x)))
    ns = spec.get("n", NS)
    xi = np.random.default_rng(rng_seed).standard_normal((ns // 2, len(x)))
    xi = np.r_[xi, -xi]  # antithetic
    dv = xi @ Lc.T
    Z = r0[rows][None, :] + dv @ J[rows].T
    lw = log_box(Z, spec.get("w", 1.0), spec.get("eps", 0.0)).sum(1) + 0.5 * (Z ** 2).sum(1)
    ok = np.isfinite(lw)
    if not ok.any():
        return x, 0.0
    lw = np.where(ok, lw - lw[ok].max(), -np.inf)
    w = np.exp(lw)
    return x + (w[:, None] * dv).sum(0) / w.sum(), float(w.sum() ** 2 / (w ** 2).sum())


def fit_all(H, C, R, bs, specs, ms=1.0, pre=0.08, sm=8.0):
    """-> params [1 + len(specs), 5] (FastFit c, eta, phi, d0, z0; row 0 Gaussian final), chi2 of the Gaussian fit, ess [len(specs)]"""
    w, S, A = FL._w(H, C)
    n, q = len(H), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = K.theta0(R[:-1], H[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4], ms)
    p_tot = pt * np.sqrt(1 + q[4] ** 2)
    x = pre * np.sqrt(1 + q[4] ** 2)
    th0 = np.sqrt(ms) * 0.0136 / p_tot * np.sqrt(x) * (1 + 0.038 * np.log(x))
    nk = 2 * (n - 1)
    real = R > 0
    white = lambda v: np.einsum("nij,nj->ni", A, H - K.traj_pre(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], sm)).ravel()
    pri = lambda v: np.r_[v[5 + n:5 + n + nk] / np.repeat(th, 2), v[5 + n + nk:] / th0]
    f = lambda v: np.r_[white(v), pri(v)] if bs is None else np.r_[white(v), pri(v), v[2] / bs]
    x0 = np.r_[q, np.zeros(nk + 2)]
    xs = np.r_[S, np.repeat(th, 2), th0, th0]
    g = least_squares(f, x0, method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
    out, ess = [FL.params(H, g.x[:5])], []
    r0 = white(g.x)
    for s in specs:
        try:
            v, e = box_mean(g.x, g.jac, r0, real, s)
            out.append(FL.params(H, v[:5]))
            ess.append(e)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            out.append(np.full(5, np.nan))
            ess.append(np.nan)
    return np.array(out), 2 * g.cost, np.array(ess)
