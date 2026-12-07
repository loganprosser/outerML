"""kf-reco: Kalman filters on the gigafitter's reco hits (batched torch, float64; imports ../gf.py read-only).
State = perigee q = (kappa, phi0, d, z0, tanl) as gf.py; every filter is linearised on a reference helix (start: the FastFit-type seed gf.seed(); with n_lin = 2 the second
pass is linearised on the first pass's output), a weak prior (PRIOR_SD x scale) centred on the reference helix starts the recursion.
Measurement models (per hit, lower sensor, reco position h and error matrix C = U diag(lam) U^T, already Lorentz-corrected, no bend):
  'official'  (kf-compare: TMTT KF) the hit is a point (r, phi, z) at its own radius r: residuals r*dphi and dz of the helix at radius r, VARIANCES taken from C and
              kept separate (no phi-z correlation, no coupling to the track curvature): v_rphi = e_phi^T C e_phi, v_z = C_zz - 2 s C_rz + s^2 C_rr (s = dz/dr of the helix);
              optional official scattering term r^2 (0.00075 / pT)^2 added to v_rphi ('scat'); no process noise; inside-out; 5 parameters (d free) or 4 (d = 0, pinned)
  'improved'  (kf-improve K4c ingredients that need no stubs) the full 3x3 hit error matrix: arc length of the hit eliminated, 2 components Q^T(h - P(s)) with covariance
              Q^T C Q (Q spans the plane normal to the track); Highland process noise theta0^2 G G^T of the hit's own radl after every hit; outside-in order, state at the
              innermost segment (no smoother needed); no Lorentz, no bend, no pre-kink (it changes no estimate without the beam row), no beam row (d0 free, tracks displaced)
"""
import numpy as np
import torch

import gf
from gf import K_FF, NS, f64, helix, wmat, wrap

PRIOR_SD = np.array([0.1, 0.1, 1.0, 10.0, 1.0])  # kappa [1/cm], phi0 [rad], d [cm], z0 [cm], tanl (weak: 1e6 or more times the posterior variance for every parameter)
D_PIN = 1e-9  # d0 = 0 mode: prior sd of d [cm]
Z_DISK, SCAT = 120.0, 0.00075
SHIFT_2S = True  # official model: 2S-disk phi-row shift on (rows reported); False = the first version (hold_disp check, shift_check.py)


def _s_closest(q, s, h, W, mk, n=3):
    """hit-error-weighted closest approach of the helix q to each hit (arc length s per hit)"""
    for _ in range(n):
        P, _, Js = helix(q, s)
        WJ = (W @ Js[..., None])[..., 0]
        s = s + (WJ * (h - P)).sum(-1) / (Js * WJ).sum(-1).clamp_min(1e-300) * mk
    return s


def _c3(U, lam):
    return U @ (lam[..., :, None] * U.transpose(-1, -2))


def pt_of(q):
    return K_FF / q[:, 0].abs().clamp_min(1e-9)


def theta0(q, radl, z):
    """Highland width per hit (fits.theta0: x/X0 = radl x path, barrel 1/sin(theta), disk 1/|cos(theta)|), pT from the reference helix"""
    tl = q[:, 4:5]
    p = pt_of(q)[:, None] * torch.sqrt(1 + tl * tl)
    path = torch.sqrt(1 + tl * tl) * torch.where(z.abs() < Z_DISK, torch.ones_like(z), 1 / tl.abs().clamp_min(1e-3))
    x = (radl * path).clamp_min(1e-4)
    return 0.0136 / p * torch.sqrt(x) * (1 + 0.038 * torch.log(x))


def kink_G(q, s):
    """d(q after a kink at arc length s)/d(azimuth kink, polar kink): position and curvature kept [B,NS,5,2] (kf-improve kink_G, analytic)"""
    B = len(q)
    _, Jp, Js = helix(q, s)
    k, tl = q[:, 0:1], q[:, 4:5]
    one = torch.ones_like(s)
    Jg = torch.stack([torch.stack([Jp[..., 0, 1], Jp[..., 0, 2], Js[..., 0]], -1), torch.stack([Jp[..., 1, 1], Jp[..., 1, 2], Js[..., 1]], -1),
                      torch.stack([one, 0 * one, k.expand_as(s)], -1)], -2)
    u = torch.linalg.solve(Jg, torch.stack([0 * one, 0 * one, one], -1)[..., None])[..., 0]
    sec = torch.sqrt(1 + tl * tl)
    z = torch.zeros_like(s)
    Gphi = torch.stack([z, u[..., 0], u[..., 1], -tl * u[..., 2], z], -1) * sec[..., None]
    Gth = torch.stack([z, z, z, -s * (1 + tl * tl), (1 + tl * tl).expand_as(s)], -1)
    return torch.stack([Gphi, Gth], -1)


def lin_improved(q, s0, b, pn):
    h, U, lam, mk = b["h"], b["U"], b["lam"], b["mk"]
    W, C3 = wmat(U, lam), _c3(U, lam)
    s = _s_closest(q, s0, h, W, mk)
    P, Jp, Js = helix(q, s)
    res = (h - P) * mk[..., None]
    t = Js / Js.norm(dim=-1, keepdim=True)
    e1 = torch.linalg.cross(t, torch.tensor([0.0, 0.0, 1.0], dtype=f64).expand_as(t), dim=-1)
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Q = torch.stack([e1, torch.linalg.cross(t, e1, dim=-1)], -1)
    Qt = Q.transpose(-1, -2)
    L = dict(m=(Qt @ res[..., None])[..., 0], H=Qt @ Jp, R=Qt @ C3 @ Q, s=s)
    if pn:
        G = kink_G(q, s)
        L["Qn"] = theta0(q, b["radl"], h[..., 2])[..., None, None] ** 2 * (G @ G.transpose(-1, -2))
    return L


def lin_official(q, s0, b, scat, exact=False):
    h, U, lam, mk = b["h"], b["U"], b["lam"], b["mk"]
    W, C3 = wmat(U, lam), _c3(U, lam)
    s = _s_closest(q, s0, h, W, mk)
    hx, hy, hz = h[..., 0], h[..., 1], h[..., 2]
    r = torch.hypot(hx, hy).clamp_min(1e-9)
    for _ in range(5):  # helix at the hit's own radius
        P, _, Js = helix(q, s)
        df = 2 * (P[..., 0] * Js[..., 0] + P[..., 1] * Js[..., 1])
        s = (s - (P[..., 0] ** 2 + P[..., 1] ** 2 - r * r) / torch.where(df.abs() < 1e-9, 1e-9 * torch.ones_like(df), df)) * mk
    P, Jp, Js = helix(q, s)
    rho = torch.hypot(P[..., 0], P[..., 1]).clamp_min(1e-9)
    ur = P[..., :2] / rho[..., None]
    den = (ur * Js[..., :2]).sum(-1)
    dsdq = -(ur[..., :, None] * Jp[..., :2, :]).sum(-2) / den[..., None]
    Jt = Jp + Js[..., :, None] * dsdq[..., None, :]
    H = torch.stack([r[..., None] * (-P[..., 1:2] * Jt[..., 0, :] + P[..., 0:1] * Jt[..., 1, :]) / rho[..., None] ** 2, Jt[..., 2, :]], -2)
    m = torch.stack([r * wrap(torch.atan2(hy, hx) - torch.atan2(P[..., 1], P[..., 0])), hz - P[..., 2]], -1)
    ep = torch.stack([-hy / r, hx / r, 0 * r], -1)
    er = torch.stack([hx / r, hy / r, 0 * r], -1)
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=f64).expand_as(ep)
    quad = lambda a, c: (a[..., :, None] * C3 * c[..., None, :]).sum((-1, -2))
    sl = Js[..., 2] / den
    if exact:  # check only (not a filter row): the full projection incl. the coupling of the hit's radial error to the helix's phi(r) and the phi-z correlation
        g = r * (-P[..., 1] * Js[..., 0] + P[..., 0] * Js[..., 1]) / rho ** 2 / den
        a1, a2 = ep - g[..., None] * er, ez - sl[..., None] * er
        R = torch.stack([torch.stack([quad(a1, a1), quad(a1, a2)], -1), torch.stack([quad(a1, a2), quad(a2, a2)], -1)], -2)
        return dict(m=m, H=H, R=R, s=s)
    vr = quad(ep, ep)
    vz = quad(ez, ez) - 2 * sl * quad(er, ez) + sl * sl * quad(er, er)
    # 2S-disk hits (|z| > 120 cm, long axis sd > 0.5 cm): the official KF shifts the phi residual by the curvature and strip-tilt terms x (radius implied by z - r), i.e. the
    # phi row is the across-strip residual against the helix at the hit's own z (kf-improve official_kf 'rs'); variance = across-strip variance
    d2s = (hz.abs() > Z_DISK) & (torch.sqrt(lam[..., 2]) > 0.5) & SHIFT_2S
    a = U[..., :, 1]
    tl = q[:, 4:5]
    sz = (hz - q[:, 3:4]) / tl * mk
    Pz, Jpz, Jsz = helix(q, sz)
    Hz_ = Jpz - Jsz[..., :, None] * (Jpz[..., 2, :] / tl[..., None])[..., None, :]
    mz_ = (a * (h - Pz)).sum(-1)
    Hp_ = (a[..., :, None] * Hz_).sum(-2)
    m = torch.stack([torch.where(d2s, mz_, m[..., 0]), m[..., 1]], -1)
    H = torch.stack([torch.where(d2s[..., None], Hp_, H[..., 0, :]), H[..., 1, :]], -2)
    vr = torch.where(d2s, lam[..., 1], vr) + ((r * SCAT / pt_of(q)[:, None]) ** 2 if scat else 0)
    R = torch.diag_embed(torch.stack([vr, vz], -1))
    return dict(m=m, H=H, R=R, s=s)


def inv2(S):
    a, bb, c, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    det = a * d - bb * c
    return torch.stack([torch.stack([d, -bb], -1), torch.stack([-c, a], -1)], -2) / det[..., None, None]


def run_kf(L, mk, prior_sd, pn, outside_in):
    """sequential 2-component updates (Joseph form) -> state increment x [B,5] and covariance C [B,5,5] of the last state"""
    B = len(mk)
    I = torch.eye(5, dtype=f64)
    x = torch.zeros(B, 5, dtype=f64)
    C = torch.diag(torch.tensor(prior_sd ** 2, dtype=f64)).expand(B, 5, 5).clone()
    for i in (range(NS)[::-1] if outside_in else range(NS)):
        H, R, m = L["H"][:, i], L["R"][:, i], L["m"][:, i]
        up = mk[:, i] > 0.5
        HC = H @ C
        K = HC.transpose(1, 2) @ inv2(R + HC @ H.transpose(1, 2))
        xn = x + (K @ (m - (H @ x[..., None])[..., 0])[..., None])[..., 0]
        IKH = I - K @ H
        Cn = IKH @ C @ IKH.transpose(1, 2) + K @ R @ K.transpose(1, 2)
        x, C = torch.where(up[:, None], xn, x), torch.where(up[:, None, None], 0.5 * (Cn + Cn.transpose(1, 2)), C)
        if pn and i > 0:  # kink of the inner module i-1, between its segment and the one just updated
            C = C + torch.where(up[:, None, None], L["Qn"][:, i - 1], torch.zeros_like(C))
    return x, C


def filt(b, model, n_lin=1, pn=False, five=True, scat=False, scale=1.0, exact=False):
    """model 'official' | 'improved' -> (perigee p [B,5], covariance C [B,5,5])"""
    p, s = gf.seed(b["h"], b["mk"])
    sd = PRIOR_SD * scale
    if not five:
        p = p.clone()
        p[:, 2] = 0
        sd = sd.copy()
        sd[2] = D_PIN
    for _ in range(n_lin):
        L = lin_improved(p, s, b, pn) if model == "improved" else lin_official(p, s, b, scat, exact)
        x, C = run_kf(L, b["mk"], sd, pn, model == "improved")
        p, s = p + x, L["s"]
    return p, C


def lut_fit(e, c, eta, edges=None):
    """kf-holistic report.lut: median error per (sign of c, |eta| bin 0.2 (capped at 13), |c| octile of the training tracks)"""
    ok = np.isfinite(e) & np.isfinite(c) & np.isfinite(eta)
    edges = np.quantile(np.abs(c[ok]), np.linspace(0, 1, 9)[1:-1])
    k, y = lut_key(c[ok], eta[ok], edges), e[ok]
    return edges, {int(u): float(np.median(y[k == u])) for u in np.unique(k)}


def lut_key(c, eta, edges):
    return (np.nan_to_num(c) > 0) * 1000 + np.minimum(np.nan_to_num(np.abs(eta)) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.nan_to_num(np.abs(c)))


def lut_apply(e, c, eta, edges, med, t):
    m = np.array([med.get(int(u), 0.0) for u in lut_key(c, eta, edges)])
    return 100 * ((1 + e / 100) / (1 + m / 100) - 1) if t == "pt" else e - m
