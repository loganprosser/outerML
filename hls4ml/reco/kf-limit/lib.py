"""kf-limit: Fisher information (Cramer-Rao limit) of the official L1 stubs, same measurement model as kf-holistic's G fit.
Parameter vector v = (perigee q5, arc length per hit, 2 scattering kinks after every hit but the last [, 2 pre-first-stub kinks]); residuals = whitened 3D hit residuals
(fits.whiteners, 5 um floor on the normal) + Highland priors on the kinks [+ beam line d = 0 +- 10 um].  J = J_w^T J_w; covariance of the 5 perigee parameters =
the 5x5 block of J^-1 (arc lengths and kinks marginalised), propagated to (d0, z0, phi, pT, eta) with fitlib.sigma.  Evaluated at the TRUE track parameters.
The same code evaluated at the fitted parameters is the Gauss-Newton covariance of the G fit (used for the pulls)."""
import os
import pickle
from pathlib import Path

import numpy as np

os.environ["L1_SNAP"] = "1"
import common as K  # noqa: E402  kf-holistic
import fitlib as FL  # noqa: E402
import fits as FT  # noqa: E402
import kfimp as M  # noqa: E402  kf-improve (official_cov, hpos, tang)

HERE = Path(__file__).resolve().parent
RECO = HERE.parent
G17 = RECO / "l1-vs-offline" / "gun17" / "fits"
T = pickle.load(open(RECO / "kf-holistic" / "modtab.pkl", "rb"))
BS = FL.BS  # beam line width 10 um
SM, PRE = 8.0, 0.08  # pre-first-stub kink: radius [cm], x/X0 at normal incidence (kf-holistic final)
STEP = np.r_[1e-9, 1e-8, 1e-7, 1e-7, 1e-8]
SCQ = np.array([1e-4, 1e-3, 1e-3, 1e-3, 1e-3])


def true_q(j):
    """perigee (kappa, phi0, d, z0, tanl) of the truth muon; kappa > 0 = centre on the left (checked against the fits in check_truth)"""
    k = -j["q"] * 0.3 * 3.8 / (100 * j["pt"])
    return np.array([k, j["phi"], j["d0h"], j["z0h"], np.sinh(j["eta"])])


def hits_of(St, bend, cov="exact", q=None, over=None):
    """lower (+ bend pseudo-hit) hits of a stub list as kf-holistic common.assemble (Lorentz corrected), plus the module detId of every hit.
    cov 'official': lower-hit covariance replaced by the official KF's (phi, z) diagonal model (bend must be False).
    over(stub, module, hit_index, C) -> C optional per-hit covariance override"""
    o = np.argsort([np.linalg.norm(s["Pin"]) for s in St])
    H, C, R, si, isp, det = [], [], [], [], [], []
    for i, k in enumerate(o):
        for m, (p, c, r) in enumerate(K.stub_hits(St[k], T, lorentz=True, bend=bend)):
            if over is not None:
                c = over(St[k], T[St[k]["detId"]], m, c)
            H.append(p), C.append(c), R.append(r), si.append(i), isp.append(m == 1), det.append(St[k]["detId"])
    H, C, R, si, isp, det = (np.array(x) for x in (H, C, R, si, isp, det))
    if cov == "official":
        C = M.official_cov(H, C, isp, St, T, q, "all")
    return H, C, R, si, isp, det


def cross_s(q, P, n, tries=12):
    """transverse arc length at which the helix q crosses the plane through P with normal n"""
    k = q[0]
    r = np.hypot(P[0], P[1])
    s = r if abs(k) < 1e-9 else 2 / k * np.arcsin(np.clip(k * r / 2, -1, 1))
    for _ in range(tries):
        f = n @ (M.hpos(q, s) - P)
        d = n @ M.tang(q, s)
        if abs(d) < 1e-4:
            return np.nan
        s -= f / d
    return s


def planes(H, det):
    return np.array([T[d]["n"] for d in det])


def arcs(q, H, det):
    n = planes(H, det)
    return np.array([cross_s(q, H[i], n[i]) for i in range(len(H))])


def jac_traj(q, ds, pre):
    """d traj / d v, [n, 3, nv], central differences"""
    n = len(ds)
    nk = 2 * (n - 1)
    v0 = np.r_[q, ds, np.zeros(nk), np.zeros(2 if pre else 0)]
    if pre:
        f = lambda v: K.traj_pre(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], SM)
    else:
        f = lambda v: FT.traj(v[:5], v[5:5 + n], v[5 + n:].reshape(-1, 2))
    st = np.r_[STEP, np.full(n, 1e-3), np.full(len(v0) - 5 - n, 1e-6)]
    J = np.empty((n, 3, len(v0)))
    for i in range(len(v0)):
        e = np.zeros(len(v0))
        e[i] = st[i]
        J[:, :, i] = (f(v0 + e) - f(v0 - e)) / (2 * st[i])
    return J


def prior_widths(R, H, q, pre, ms=1.0, rscale=None):
    """Highland widths of the kinks after every hit but the last (K.theta0, kf-holistic) and of the pre-first-stub kink; true pT from q"""
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    p = pt * np.sqrt(1 + q[4] ** 2)
    Rr = R[:-1] if rscale is None else R[:-1] * rscale[:-1]
    th = K.theta0(Rr, H[:-1, 2], p, q[4], ms)
    x = PRE * np.sqrt(1 + q[4] ** 2)
    th0 = np.sqrt(ms) * 0.0136 / p * np.sqrt(x) * (1 + 0.038 * np.log(x))
    return th, th0


def cov5(J, C, R, H, q, pre, scat, beam, ms=1.0, rscale=None, rscale_true=None, Ct=None):
    """5x5 perigee covariance of the model: whitened hits (+ kink priors if scat, + pre-kink if pre, + beam line).
    rscale: radiation length factor per hit that the model itself uses (known material).
    rscale_true: the material really present (per hit factor); the estimator keeps the priors of `R` (assumed) -> sandwich covariance of that estimator
    Ct: true hit covariances [n,3,3] (the estimator keeps the weights of C) -> sandwich covariance"""
    n = len(H)
    A, _ = FT.whiteners(C)
    nv = J.shape[2]
    Jw = -np.einsum("nij,njk->nik", A, J).reshape(3 * n, nv)
    rows = [Jw]
    th, th0 = prior_widths(R, H, q, pre, ms, rscale)
    nk = 2 * (n - 1)
    keep = np.ones(nv, bool)
    var_y = [np.ones(3 * n)]
    if scat:
        P = np.zeros((nk + (2 if pre else 0), nv))
        P[np.arange(nk), 5 + n + np.arange(nk)] = 1 / np.repeat(th, 2)
        if pre:
            P[nk + np.arange(2), 5 + n + nk + np.arange(2)] = 1 / th0
        rows.append(P)
        tt = prior_widths(R, H, q, pre, ms, rscale_true)[0] if rscale_true is not None else th
        var_y.append(np.r_[(np.repeat(tt, 2) / np.repeat(th, 2)) ** 2, np.ones(2 if pre else 0)])
    else:
        keep[5 + n:] = False
    if beam:
        b = np.zeros((1, nv))
        b[0, 2] = 1 / BS
        rows.append(b)
        var_y.append(np.ones(1))
    Jf = np.vstack(rows)[:, keep]
    S = np.r_[SCQ, np.ones(n), np.repeat(th, 2) if scat else [], [th0] * 2 if (scat and pre) else []]
    JS = Jf * S[None, :]
    Mi = np.linalg.pinv(JS.T @ JS, hermitian=True)
    if rscale_true is None and Ct is None:
        cov = S[:, None] * Mi * S[None, :]
    else:
        vy = np.concatenate(var_y)
        Sig = np.diag(vy)
        if Ct is not None:
            for i in range(n):
                Sig[3 * i:3 * i + 3, 3 * i:3 * i + 3] = A[i] @ (Ct[i] + FT.EPS * np.eye(3)) @ A[i].T
        cov = S[:, None] * (Mi @ JS.T @ Sig[:JS.shape[0], :JS.shape[0]] @ JS @ Mi) * S[None, :]
    return cov[:5, :5]


def sig_ff(H, q, cov):
    """-> (d0 um, z0 um, phi mrad, x = sigma_c/|c|, eta 1e-4); pT sigma in % = 100 x"""
    s = FL.sigma(H, q, cov)  # d0, z0 um; phi mrad; pt %; eta 1e-4
    return np.array([s[0], s[1], s[2], s[3] / 100.0, s[4]])


# ---- jackets for the sets
def configs(St, q, cov_mode_list=None):
    """pre-compute the geometry (hits, arc lengths, Jacobians) for the four (bend, pre) combinations"""
    out = {}
    for bend in (0, 1):
        H, C, R, si, isp, det = hits_of(St, bool(bend), "exact")
        s = arcs(q, H, det)
        if np.isnan(s).any():
            raise ValueError("no plane crossing")
        ds = np.diff(np.r_[0.0, s])
        out[bend] = dict(H=H, C=C, R=R, si=si, isp=isp, det=det, s=s, ds=ds, J={pre: jac_traj(q, ds, pre) for pre in (0, 1)})
    return out
