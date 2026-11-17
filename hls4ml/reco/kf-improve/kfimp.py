"""kf-improve: (1) a Python port of the default CMSSW L1 KF (TMTT KFParamsComb, float, 4/5 par) run on each official track's final stub set,
(2) a general Kalman filter on the perigee parameters with process noise (scattering kinks), 3D stub hits, bend pseudo-hit, Lorentz, smoother.
Perigee parameters q = (kappa, phi0, d, z0, tanl) as fits.traj / fit3d.helix (kappa > 0: centre on the left, i.e. negative charge).
"""
import os

import numpy as np

os.environ["L1_SNAP"] = "1"
import common as K  # noqa: E402  (kf-holistic: module table, stub_hits, degrade)
import fitlib as FL  # noqa: E402
import fits as FT  # noqa: E402

IPR = 3.8112 * 2.99792458e10 / 1e13  # TMTT invPtToInvR [1/cm per 1/GeV] with the hybrid B = 3.8112 T
PITCH = {True: 0.01, False: 0.009}
LEN = {True: 0.1467, False: 5.025}
SQ12 = np.sqrt(12.0)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- 1. official KF port
def stub_geo(S, T, alpha_sign=1.0):
    """official-KF stub quantities from the official final stub list (cluster position Pin, module table); ordered by |P|"""
    out = []
    for d in sorted(S, key=lambda d: np.linalg.norm(d["Pin"])):
        t = T[d["detId"]]
        P = d["Pin"]
        r = float(np.hypot(P[0], P[1]))
        ps, barrel = bool(t["ps"]), bool(t["barrel"])
        alpha = 0.0
        if (not barrel) and (not ps):
            v = t["v"][:2]
            rh = P[:2] / r
            alpha = alpha_sign * float((rh[0] * v[1] - rh[1] * v[0]) * np.sign(rh @ v) / (r * np.linalg.norm(v)))  # sin(angle strip/radial)/r = X/r^2 as L1TStub::alpha
        xs = float(np.sign(t['x'][:2] @ np.array([-P[1], P[0]]) / r)) if (not barrel) and (not ps) else 0.0
        su, sv = PITCH[ps] / SQ12, LEN[ps] / SQ12
        C3 = su * su * np.outer(t["x"], t["x"]) + sv * sv * np.outer(t["v"], t["v"]) + 2.5e-7 * np.eye(3)
        out.append(dict(C3=C3, xs=xs, r=r, phi=float(np.arctan2(P[1], P[0])), z=float(P[2]), ps=ps, barrel=barrel, tilted=bool(barrel and abs(t["n"][2]) > 0.02), alpha=alpha,
                        a=(PITCH[ps] / SQ12) ** 2, b=(LEN[ps] / SQ12) ** 2))
    return out


def official_kf(G, seed, npar, scat=0.00075, ho=True, alpha_on=True, exact_cov=False):
    """KFParamsComb on the stubs G (no combinatorics), seed = (q/pT [1/GeV], phi0 global, z0, tanL, d0).  State (inv2R, phi0, z0, tanL[, d0]) at r = 0.
    -> (q/pT, phi0, z0, tanL, d0, chi2rphi, chi2rz).  Line references: KFParamsComb.cc (seedC, matrixV, matrixH), KFbase.cc (residual, adjustState, adjustChi2)"""
    qpt, phi_s, z0s, tl0, d0s = seed
    n = npar
    x = np.array([IPR * qpt / 2, 0.0, z0s, tl0] + ([d0s] if n == 5 else []))  # phi0 relative to the seed (sector phi irrelevant: linear in phi0)
    C = np.zeros((n, n))
    C[0, 0], C[1, 1], C[2, 2], C[3, 3] = (0.0314 * IPR / 2) ** 2, 0.0102 ** 2, 5.0 ** 2, 0.5 ** 2
    if n == 5:
        C[4, 4] = 1.0
    cand_inv2R = IPR * qpt / 2
    cand_pt = abs(1.0 / qpt)
    sig2 = (scat / cand_pt) ** 2
    chi_rphi = chi_rz = 0.0
    for g in G:
        r, z = g["r"], g["z"]
        H = np.zeros((2, n))
        H[0, 0], H[0, 1], H[1, 2], H[1, 3] = -r, 1.0, 1.0, r
        if n == 5:
            H[0, 4] = -1.0 / r
        hx = H @ x
        d = np.array([wrap(g["phi"] - phi_s - hx[0]), z - hx[1]])
        tanl = x[3]
        if ho:
            corr = r * cand_inv2R
            c0 = corr ** 3 / 6.0
            dS = r * corr ** 2 / 6.0
            c1 = -dS * tanl
            if n == 5:
                c0 += (x[4] / r) ** 3 / 6.0
            if (not g["barrel"]) and (not g["ps"]) and not exact_cov:
                rs = (z - x[2]) / tanl - r - dS
                c0 += cand_inv2R * rs
                if alpha_on:
                    c0 += g["alpha"] * rs
            d = d + np.array([c0, c1])
        a, b = g["a"], g["b"]
        if g["barrel"]:
            vphi = a / r ** 2 + sig2
            vz = b * (0.886454 * abs(z) / r + 0.504148) ** 2 if g["tilted"] else b
        else:
            vphi = a / r ** 2 + sig2
            vz = b * tanl ** 2
        V = np.diag([vphi, vz])
        if exact_cov:  # exact projection of the module-geometry covariance on the (phi, z) residuals: error of the stub point delta ~ C3, residual errors
            rh = np.array([np.cos(g["phi"]), np.sin(g["phi"]), 0.0])  # phi_res = e_phi.delta/r + inv2R r.delta ; z_res = delta_z - tanL r.delta
            ep = np.array([-np.sin(g["phi"]), np.cos(g["phi"]), 0.0]) / r + cand_inv2R * rh
            ez = np.array([0.0, 0.0, 1.0]) - tanl * rh
            V = np.array([[ep @ g["C3"] @ ep + sig2, ep @ g["C3"] @ ez], [ep @ g["C3"] @ ez, ez @ g["C3"] @ ez]])
        R = V + H @ C @ H.T
        Ri = np.linalg.inv(R) if np.linalg.det(R) > 0 else 9.9e9 * np.eye(2)
        Kg = C @ H.T @ Ri
        x = x + Kg @ d
        C = (np.eye(n) - Kg @ H) @ C
        chi_rphi += d[0] * d[0] * Ri[0, 0] + 2 * d[0] * d[1] * Ri[0, 1]
        chi_rz += d[1] * d[1] * Ri[1, 1]
    return np.array([2 * x[0] / IPR, phi_s + x[1], x[2], x[3], x[4] if n == 5 else 0.0, chi_rphi, chi_rz])


def official_cov(Hh, Ch, isps, St, T, q, which):
    """replace the stub covariance of lower hits by the official KF's (phi,z) diagonal model, exactly-known r:  C = a e_phi e_phi^T + vz zz^T
    (barrel: vz = b, tilted: b*(0.886|z|/r + 0.504)^2; disk: b tanl^2).  which = 'all' | 'tilt' | 'disk' (only those module classes)"""
    G = stub_geo(St, T)
    C = Ch.copy()
    k = -1
    for j in range(len(Hh)):
        if isps[j]:
            continue
        k += 1
        g = G[k]
        use = which == "all" or (which == "tilt" and g["barrel"] and g["tilted"]) or (which == "disk" and not g["barrel"])
        if not use:
            continue
        r = np.hypot(Hh[j][0], Hh[j][1])
        ph = np.array([-Hh[j][1], Hh[j][0], 0.0]) / r
        vz = g["b"] * (0.886454 * abs(g["z"]) / r + 0.504148) ** 2 if (g["barrel"] and g["tilted"]) else (g["b"] if g["barrel"] else g["b"] * q[4] ** 2)
        C[j] = g["a"] * np.outer(ph, ph) + vz * np.outer([0, 0, 1.0], [0, 0, 1.0])
    return C


# ---------------------------------------------------------------- 2. general KF with process noise on perigee parameters
def hpos(q, s):
    k, f, d, z, tl = q
    chord = s * np.sinc(k * s / (2 * np.pi))
    return np.array([d * np.sin(f) + chord * np.cos(f + k * s / 2), -d * np.cos(f) + chord * np.sin(f + k * s / 2), z + tl * s])


HSTEP = np.array([1e-9, 1e-7, 1e-5, 1e-5, 1e-7])


def jac(q, s):
    J = np.empty((3, 5))
    for i in range(5):
        e = np.zeros(5)
        e[i] = HSTEP[i]
        J[:, i] = (hpos(q + e, s) - hpos(q - e, s)) / (2 * HSTEP[i])
    return J


def tang(q, s):
    k, f, d, z, tl = q
    return np.array([np.cos(f + k * s), np.sin(f + k * s), tl])


def find_s(q, H, W):
    r = np.hypot(H[0], H[1])
    k = q[0]
    s = r if abs(k) < 1e-9 else 2 / k * np.arcsin(np.clip(k * r / 2, -1, 1))
    for _ in range(4):
        t = tang(q, s)
        res = H - hpos(q, s)
        den = t @ W @ t
        s += (t @ W @ res) / den
    return s


def kink_G(q, s):
    """d(q after kink)/d(kappa_phi, kappa_theta) at transverse arc length s, position kept, curvature kept: 5x2"""
    k, f, d, z, tl = q
    lam = np.arctan(tl)

    def gxy(u):
        return np.r_[hpos(np.array([k, f + u[0], d + u[1], z, tl]), s + u[2])[:2], u[0] + k * u[2]]

    Jg = np.empty((3, 3))
    h = np.array([1e-7, 1e-5, 1e-5])
    for i in range(3):
        e = np.zeros(3)
        e[i] = h[i]
        Jg[:, i] = (gxy(e) - gxy(-e)) / (2 * h[i])
    u = np.linalg.solve(Jg, np.array([0.0, 0.0, 1.0]))  # per unit of direction-angle kink
    sec = 1.0 / np.cos(lam)
    Gphi = np.array([0.0, u[0], u[1], -tl * u[2], 0.0]) * sec
    Gth = np.array([0.0, 0.0, 0.0, -s * (1 + tl * tl), 1 + tl * tl])
    return np.stack([Gphi, Gth], 1)


def build_steps(Hh, Ch, Rh, si, isps, q, bs_floor=2.5e-7, scat_unc=0.0, pt_seed=None):
    """reference quantities of every module step: list of dict(meas=[(m(2), Hm(2x5), R(2x2))], s (kink location), radl) along the reference helix q.
    scat_unc: official-style uncorrelated phi variance (r*sigma)^2 added in the phi direction of every lower hit"""
    steps = []
    for i in range(si.max() + 1):
        idx = np.where(si == i)[0]
        meas, s_lo = [], None
        for j in idx:
            Cj = Ch[j] + bs_floor * np.eye(3)
            if scat_unc > 0 and not isps[j]:
                r = np.hypot(Hh[j][0], Hh[j][1])
                ph = np.array([-Hh[j][1], Hh[j][0], 0.0]) / r
                Cj = Cj + scat_unc * r * r * np.outer(ph, ph)
            s = find_s(q, Hh[j], np.linalg.inv(Cj))
            t = tang(q, s)
            t = t / np.linalg.norm(t)
            e1 = np.cross(t, [0.0, 0.0, 1.0])
            if np.linalg.norm(e1) < 1e-3:
                e1 = np.cross(t, [1.0, 0.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(t, e1)
            Q = np.stack([e1, e2], 1)
            meas.append((Q.T @ (Hh[j] - hpos(q, s)), Q.T @ jac(q, s), Q.T @ Cj @ Q))
            if s_lo is None:
                s_lo = s
        steps.append(dict(meas=meas, s=s_lo, radl=Rh[idx[0]], z=Hh[idx[0]][2]))
    return steps


def theta_of(step, qs, ms):
    """Highland width (both angles) at the step, with the state's own pT (qs = full perigee params of the state)"""
    pt = 0.3 * 3.8 / (100 * max(abs(qs[0]), 1e-7))
    tl = qs[4]
    return np.sqrt(ms) * FT.theta0(np.array([step["radl"]]), np.array([step["z"]]), pt * np.sqrt(1 + tl * tl), tl)[0]


def prior(beam, sig_beam=1e-3):
    sd = np.array([2 * 0.0314 * IPR / 2, 0.0102, sig_beam if beam else 1.0, 5.0, 0.5])
    return np.diag(sd ** 2)


def run_kf(steps, q, beam, mode="rts", pn=True, ms=1.0, pre=None, pt_q="state", q_fix=None, sig_beam=1e-3, prior_scale=1.0):
    """Kalman filter on the perigee parameters (F = identity, process noise Q = theta0^2 (G_phi G_phi^T + G_theta G_theta^T) after every module).
    mode: 'filter' = last filtered state (describes the outermost segment); 'rts' = Rauch-Tung-Striebel smoothing back to the first segment;
          'oi' = outside-in refit (reverse order, Q with the pT of q_fix = pass-1 output) whose last state is the innermost segment.
    pre = (x/X0 at normal incidence, radius cm): kink before the first stub; the first segment is then the beam-line segment.
    beam: d0 = 0 +- sig_beam as a prior on the first segment (rts/filter) or a last measurement on the innermost segment (oi).
    -> perigee params at the start of the track (5), diag of the covariance of that state"""
    n = len(steps)
    ptot_f = lambda qq: 0.3 * 3.8 / (100 * max(abs(qq[0]), 1e-7)) * np.sqrt(1 + qq[4] ** 2)
    use_state = (pt_q == "state") or q_fix is None
    qsrc = lambda x_: (q + x_) if use_state else q_fix

    def Qk(i, qs):
        if not pn:
            return np.zeros((5, 5))
        G = kink_G(q, steps[i]["s"])
        th = theta_of(steps[i], qs, ms)
        return th * th * (G @ G.T)

    def Qpre(qs):
        G = kink_G(q, pre[1])
        xx = pre[0] * np.sqrt(1 + qs[4] ** 2)
        th = np.sqrt(ms) * 0.0136 / ptot_f(qs) * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
        return th * th * (G @ G.T)

    oi = mode == "oi"
    sb = beam and not oi
    C = prior(sb, sig_beam) * prior_scale
    if sb:
        C[2, 2] = sig_beam ** 2  # the beam-line width is not part of the seed prior
    x = np.array([0.0, 0.0, -q[2] if sb else 0.0, 0.0, 0.0])
    seg = []
    if pre is not None and not oi:
        Qp = Qpre(qsrc(x))
        seg.append((x.copy(), C.copy(), Qp))
        C = C + Qp
    order = list(range(n))[::-1] if oi else list(range(n))
    for pos, i in enumerate(order):
        for (m, Hm, R) in steps[i]["meas"]:
            S = R + Hm @ C @ Hm.T
            Kg = C @ Hm.T @ np.linalg.inv(S)
            x = x + Kg @ (m - Hm @ x)
            C = 0.5 * ((np.eye(5) - Kg @ Hm) @ C + ((np.eye(5) - Kg @ Hm) @ C).T)
        if oi:
            Qi = Qk(i - 1, qsrc(x)) if i > 0 else np.zeros((5, 5))
        else:
            Qi = Qk(i, qsrc(x)) if pos < n - 1 else np.zeros((5, 5))
        seg.append((x.copy(), C.copy(), Qi))
        C = C + Qi
    if oi:
        if pre is not None:
            C = C + Qpre(qsrc(x))
        if beam:
            hb = np.zeros(5)
            hb[2] = 1.0
            Sg = hb @ C @ hb + sig_beam ** 2
            Kg = C @ hb / Sg
            x = x + Kg * (-(q[2] + x[2]))
            C = C - np.outer(Kg, hb @ C)
        return q + x, np.diag(C)
    if mode == "filter":
        return q + seg[-1][0], np.diag(seg[-1][1])
    xs = seg[-1][0]
    for j in range(len(seg) - 2, -1, -1):
        xf, Cf, Qj = seg[j]
        A = np.linalg.solve((Cf + Qj).T, Cf.T).T  # Cf (Cf+Q)^-1
        xs = xf + A @ (xs - xf)
    return q + xs, np.diag(seg[0][1])
