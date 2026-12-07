"""boxcheap part A: fixed-step Gauss-Newton form of the holistic fit (kf-holistic final model, as boxfast/bflib.fit_all) with the EP moment step inside the step sequence.
Seeds: 'FF' = closed-form seed of fitlib._w (Kasa circle + z line, 5 perigee + n arc lengths; no LM), 'W' = the holistic fit's own start (converged W fit, LM, no kinks).
Every row = fixed number of full Gauss-Newton steps (Jacobian re-evaluated at each iterate by 2-point differences as least_squares does, 41 parameters, dense solve).
GN(x, sites): M = J^T J + Jr^T (lam-1) Jr, g = J^T f + Jr^T (lam (z - s) - z), x -= M^-1 g   (as bflib.ep_run).
EP(x): per real hit cavity variance c from the table (bflib cavtab), cavity mean zc = z (1 + c) [Gaussian start lam = 1, s = 0], moments of the truncated Gaussian from the 0.25 x 0.25 table
(bflib.lut_moments) or exact, site lam' = 1/vt - 1/c, s' = (mt/vt - zc/c)/lam'.  zmode 'cur': z of the current iterate; 'pred': z + Jr dx_plain (z after the plain Gaussian step).
Row programs (strings): 'g' = plain GN step, 'e' = EP sites computed at the current iterate then used by the NEXT 'g' (so 'g e g' = A1: no extra step; 'g g e g' = A2)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative

import common as K
import fitlib as FL
import fits as FT
import bflib as B

F3 = FT.F3


def setup(H, C, R, bs, seed, ms=1.0, pre=0.08, sm=8.0):
    A, _ = FT.whiteners(C)
    n = len(H)
    a, b, c = np.linalg.lstsq(np.column_stack([H[:, 0], H[:, 1], np.ones(n)]), -(H[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc, Rr = F3.geo_circle(H[:, :2], -a / 2, -b / 2, np.sqrt(a * a / 4 + b * b / 4 - c))
    dz, tanl, s = F3.zline(H, xc, yc, Rr)
    qff = np.r_[F3.to_perigee(H, xc, yc, Rr, dz, tanl, s), np.diff(np.r_[0.0, s])]
    xk, yk, Rk = -a / 2, -b / 2, np.sqrt(a * a / 4 + b * b / 4 - c)  # Kasa circle, no geometric refinement
    dzk, tk, sk = F3.zline(H, xk, yk, Rk)
    qkasa = np.r_[F3.to_perigee(H, xk, yk, Rk, dzk, tk, sk), np.diff(np.r_[0.0, sk])]
    if seed == "K":  # fully closed form: priors and the table lookup from the seed's own pT / tanl, no LM anywhere
        q = qkasa
        A_ = A
    else:
        w, S, A_ = FL._w(H, C)  # W fit (same call as bflib.fit_all): seed pT / tanl for the priors; 'W' start; 'KW' = Kasa start with these priors
        q = w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = K.theta0(R[:-1], H[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4], ms)
    p_tot = pt * np.sqrt(1 + q[4] ** 2)
    xx = pre * np.sqrt(1 + q[4] ** 2)
    th0 = np.sqrt(ms) * 0.0136 / p_tot * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
    nk = 2 * (n - 1)
    white = lambda v: np.einsum("nij,nj->ni", A_, H - K.traj_pre(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], sm)).ravel()
    pri = lambda v: np.r_[v[5 + n:5 + n + nk] / np.repeat(th, 2), v[5 + n + nk:] / th0]
    f = lambda v: np.r_[white(v), pri(v)] if bs is None else np.r_[white(v), pri(v), v[2] / bs]
    x0 = np.r_[{"FF": qff, "K": qkasa, "KW": qkasa}.get(seed, q), np.zeros(nk + 2)]
    return f, x0, None, np.flatnonzero(R > 0) * 3 + 2, q


_JC = {}


def fj(f, x):
    """residual vector and Jacobian at x (cached per call of run: rows that share a prefix of steps reuse them)"""
    k = x.tobytes()
    if k not in _JC:
        fx = f(x)
        _JC[k] = (fx, approx_derivative(f, x, method="2-point", f0=fx))
    return _JC[k]


def gn(f, x, rows, lam=None, s=None, dxz=False):
    """one (weighted) Gauss-Newton step from x -> x_new (and, if dxz, the predicted z after the plain Gaussian step)"""
    fx, J = fj(f, x)
    JtJ = J.T @ J
    Jr = J[rows]
    z = fx[rows]
    if lam is None:
        return x - np.linalg.solve(JtJ, J.T @ fx)
    M = JtJ + (Jr * (lam - 1)[:, None]).T @ Jr
    g = J.T @ fx + Jr.T @ (lam * (z - s) - z)
    return x - np.linalg.solve(M, g)


def ep_sites(f, x, rows, ctab, T, zmode="cur"):
    """-> lam', s' per real hit at iterate x (cavity from the table ctab)"""
    fx, J = fj(f, x)
    Jr = J[rows]
    z = fx[rows]
    if zmode == "pred":
        z = z - Jr @ np.linalg.solve(J.T @ J, J.T @ fx)
    c = ctab
    zc = z * (1.0 + c)
    mt, vt = B.lut_moments(zc, c, B.R3, T) if T is not None else B.moments(zc, c, B.R3)
    ln = np.maximum(1.0 / vt - 1.0 / c, 0.0)
    sn = np.where(ln > 1e-9, (mt / vt - zc / c) / np.maximum(ln, 1e-9), 0.0)
    return ln, sn


_LUTS = {}


def lut_for(bmin):
    """moment table 0.25 x 0.25 with lower beta edge bmin (None = exact moments); bflib's table has bmin = 0.25"""
    if bmin is None:
        return None
    if bmin not in _LUTS:
        _LUTS[bmin] = B.make_lut(0.25, 0.25, bmin=bmin)
    return _LUTS[bmin]


def run(H, C, R, bs, cls, progs, tabc, seed, T=None, ms=1.0, pre=0.08, sm=8.0):
    """progs: list of dict(prog 'g g' | 'g e g' | ..., zmode, lut bool) -> params [1 + len(progs) (+ LM conv row 0), 5]; row 0 = converged LM (as bflib row 0) only if LMROW"""
    _JC.clear()
    f, x0, xs, rows, q = setup(H, C, R, bs, seed, ms, pre, sm)
    real = R > 0
    cl = cls[real]
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    ptb = "%d" % np.searchsorted([5.0, 10.0, 30.0], pt)
    pat = ",".join(cl)

    def look(i, k):
        for key in (f"{pat}|{ptb}|{i}", f"{pat}|{i}", k + "|" + ptb, k):
            if key in tabc:
                return tabc[key]
        return 1.0
    ctab = np.array([look(i, k) for i, k in enumerate(cl)])
    out = []
    for p in progs:
        try:
            x = x0.copy()
            lam = s = None
            for tok in p["prog"].split():
                if tok == "g":
                    x = gn(f, x, rows, lam, s)
                    lam = s = None
                elif tok == "e":
                    lam, s = ep_sites(f, x, rows, ctab, lut_for(p.get("lutb", 0.25)), p.get("zmode", "cur"))
            out.append(FL.params(H, x[:5]))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            out.append(np.full(5, np.nan))
    return np.array(out)
