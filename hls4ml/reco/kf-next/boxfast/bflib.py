"""boxfast: cheap approximation of the box-likelihood posterior mean on top of the kf-holistic final fit (same fit as box/boxlib.py, row 0 = Gaussian final fit).
Truncated-Gaussian moment matching (EP / assumed-density step), per real hit i (z_i = whitened along-strip residual, unit variance = sigma_v, true crossing inside |z| <= sqrt3 w):
  site i: Gaussian factor exp(-lam_i (z - s_i)^2 / 2), start lam = 1, s = 0 (the Gaussian fit).
  cavity (all other information): precision 1/c = 1/p - lam,  mean z_c = c (zhat/p - lam s),  p = J_i Sigma J_i^T = posterior variance of z_i from the fit's own covariance
  box -> truncated Gaussian moments (m_t, v_t) of N(z_c, c) on [-h, h]
  ep:    new site lam' = 1/v_t - 1/c, s' = (m_t/v_t - z_c/c)/lam'            (cavity not counted twice)
  naive: new measurement mean m_t, variance v_t (cavity counted twice); with cav = 'full' the cavity is the full posterior N(zhat, p) (the literal reading of the task)
  then one weighted Gauss-Newton step with the changed along rows (J of the LM solution, residuals re-evaluated nonlinearly), iterated nit times.
cav = 'exact' (p from the covariance of all 41 parameters), 'tab' (c per hit class from a table: no covariance), 'full'.  lut = (dbeta, de): moments from a 2-d table with bilinear interpolation."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import log_ndtr

import common as K
import fitlib as FL

R3 = np.sqrt(3.0)
LOG2PI = 0.5 * np.log(2 * np.pi)


def moments(zc, c, h):
    """truncated-Gaussian mean and variance of N(zc, c) on [-h, h] (exact, log-space)"""
    sg = np.sqrt(c)
    s = np.where(zc >= 0, 1.0, -1.0)
    zz = np.abs(zc) / sg  # mirror to zc >= 0
    b0 = h / sg
    a, b = -b0 - zz, b0 - zz  # a < 0 always (a+b <= 0 after mirroring)
    la, lb = log_ndtr(a), log_ndtr(b)
    lz = lb + np.log(-np.expm1(np.minimum(la - lb, -1e-300)))
    pa, pb = np.exp(-0.5 * a * a - LOG2PI - lz), np.exp(-0.5 * b * b - LOG2PI - lz)
    d = pa - pb
    var = 1 + a * pa - b * pb - d * d
    var = np.clip(var, 1e-9, np.minimum(1.0, (b - a) ** 2 / 4))
    return s * (zz + d) * sg, var * c  # mean in z (mirrored back)


def make_lut(dbeta=0.25, de=0.25, bmax=6.0, emin=-6.0, emax=8.0, bmin=0.25):
    """2-d table over beta = h/sigma_c in [0, bmax], e = |z_c|/sigma_c - beta in [emin, emax]: q = (m_t - h)/sigma_c (mirrored for z_c >= 0), rho = c/v_t - 1"""
    be = np.arange(bmin, bmax + 1e-9, dbeta)
    ee = np.arange(emin, emax + 1e-9, de)
    B_, E_ = np.meshgrid(be, ee, indexing="ij")
    zz = E_ + B_
    mt, vt = moments(zz, np.ones_like(zz), B_)
    return dict(be=be, ee=ee, q=(mt - B_), rho=1.0 / np.maximum(vt, 1e-12) - 1.0, dbeta=dbeta, de=de, bmax=bmax, bmin=bmin, emin=emin, emax=emax)


def lut_moments(zc, c, h, T):
    sg = np.sqrt(c)
    s = np.where(zc >= 0, 1.0, -1.0)
    zz = np.abs(zc) / sg
    beta = h / sg
    e = zz - beta
    bi = np.clip(beta, T["bmin"], T["bmax"]) - T["bmin"]
    ec = np.clip(e, T["emin"], T["emax"])
    x, y = bi / T["dbeta"], (ec - T["emin"]) / T["de"]
    i0, j0 = np.minimum(x.astype(int), len(T["be"]) - 2), np.minimum(y.astype(int), len(T["ee"]) - 2)
    fx, fy = x - i0, y - j0
    g = lambda A: (A[i0, j0] * (1 - fx) * (1 - fy) + A[i0 + 1, j0] * fx * (1 - fy) + A[i0, j0 + 1] * (1 - fx) * fy + A[i0 + 1, j0 + 1] * fx * fy)
    q, rho = g(T["q"]), g(T["rho"])
    mt = s * (h + sg * q)
    vt = c / (1 + rho)
    free = e < T["emin"]  # edge beyond 6 sigma on both sides: no truncation
    return np.where(free, zc, mt), np.where(free, c, vt)


def ep_run(x, J, ffun, rows, sel, cls, spec, tabc, T):
    """-> list of solutions x after 1..nit iterations"""
    JtJ = J.T @ J
    Jr = J[rows]
    m = len(rows)
    lam, s = np.ones(m), np.zeros(m)
    h = R3 * spec.get("w", 1.0)
    xk, outs = x.copy(), []
    for _ in range(spec["nit"]):
        fk = ffun(xk)
        z = fk[rows]
        M = JtJ + (Jr * (lam - 1)[:, None]).T @ Jr
        if spec["cav"] == "exact" or spec["cav"] == "full":
            p = np.einsum("ij,ji->i", Jr, np.linalg.solve(M, Jr.T))
        else:
            c0 = cls  # per-hit cavity variance (table lookup done in fit_all)
            p = 1.0 / (1.0 / c0 + lam)
        if spec["cav"] == "full":
            c, zc = p, z
        else:
            c = 1.0 / np.maximum(1.0 / p - lam, 1e-9)
            zc = c * (z / p - lam * s)
        mt, vt = lut_moments(zc, c, h, T) if T is not None else moments(zc, c, h)
        if spec["mode"] == "ep":
            ln = np.maximum(1.0 / vt - 1.0 / c, 0.0)
            sn = np.where(ln > 1e-9, (mt / vt - zc / c) / np.maximum(ln, 1e-9), 0.0)
        else:
            ln, sn = 1.0 / vt, mt
        lam, s = np.where(sel, ln, 1.0), np.where(sel, sn, 0.0)
        M = JtJ + (Jr * (lam - 1)[:, None]).T @ Jr
        g = J.T @ fk + Jr.T @ (lam * (z - s) - z)
        xk = xk - np.linalg.solve(M, g)
        outs.append(xk.copy())
    return outs


def fit_all(H, C, R, bs, cls, variants, tabc=None, ms=1.0, pre=0.08, sm=8.0, diag=None):
    """variants: list of dict(sel 'both'|'ps'|'2s', mode, cav, lut None|(db,de), nit, w) -> params [1 + sum(nit), 5] (row 0 Gaussian final fit), column order as FL.params;
    cls = per hit class id (-1 pseudo-hit); same LM fit as box/boxlib.fit_all"""
    w, S, A = FL._w(H, C)
    n, q = len(H), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = K.theta0(R[:-1], H[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4], ms)
    p_tot = pt * np.sqrt(1 + q[4] ** 2)
    xx = pre * np.sqrt(1 + q[4] ** 2)
    th0 = np.sqrt(ms) * 0.0136 / p_tot * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
    nk = 2 * (n - 1)
    real = R > 0
    white = lambda v: np.einsum("nij,nj->ni", A, H - K.traj_pre(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], sm)).ravel()
    pri = lambda v: np.r_[v[5 + n:5 + n + nk] / np.repeat(th, 2), v[5 + n + nk:] / th0]
    f = lambda v: np.r_[white(v), pri(v)] if bs is None else np.r_[white(v), pri(v), v[2] / bs]
    x0 = np.r_[q, np.zeros(nk + 2)]
    xs = np.r_[S, np.repeat(th, 2), th0, th0]
    g = least_squares(f, x0, method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
    out = [FL.params(H, g.x[:5])]
    rows = np.flatnonzero(real) * 3 + 2
    c_ps = R[real] > 0.03  # PS radiation length 0.043, 2S 0.0189
    cl = cls[real]
    ptb = "%d" % np.searchsorted([5.0, 10.0, 30.0], pt)  # seed pT bin
    tb = tabc or {}
    pat = ",".join(cl)
    def look(i, k):
        for key in (f"{pat}|{ptb}|{i}", f"{pat}|{i}", k + "|" + ptb, k):
            if key in tb:
                return tb[key]
        return 1.0
    c_tab = np.array([look(i, k) for i, k in enumerate(cl)])
    if diag is not None:
        Jr = g.jac[rows]
        p = np.einsum("ij,ji->i", Jr, np.linalg.solve(g.jac.T @ g.jac, Jr.T))
        Jz = Jr[:, [3, 4]]  # reduced model: only (z0, tanl) from the along rows (no scattering)
        pr = np.einsum("ij,ji->i", Jz, np.linalg.solve(Jz.T @ Jz, Jz.T))
        diag.append((cl, ptb, p, p / (1 - p), g.fun[rows], pr, pr / np.maximum(1 - pr, 1e-9)))
    for v in variants:
        sel = {"both": np.ones(len(rows), bool), "ps": c_ps, "2s": ~c_ps}[v["sel"]]
        T = make_lut(*v["lut"]) if v.get("lut") else None
        try:
            xs_ = ep_run(g.x, g.jac, f, rows, sel, c_tab, v, None, T)
            for xk in xs_:
                out.append(FL.params(H, xk[:5]))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            out += [np.full(5, np.nan)] * v["nit"]
    return np.array(out), 2 * g.cost
