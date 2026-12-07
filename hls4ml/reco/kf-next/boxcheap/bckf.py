"""boxcheap part B: EP truncated-Gaussian moment step inside the improved Kalman filter K4c (kf-improve/kfimp.py: forward filter K3a for the pT of the process noise, then the outside-in
filter with pre-first-stub kink and beam row; F = identity on the perigee parameters, process noise after every module).
Along coordinate of a real (lower) hit in the 2-d track-frame measurement (m, Hm, R): m = Q^T (hit - helix point), R = Q^T (su^2 x x^T + sv^2 v v^T + floor) Q;  a = Q^T v, b = second row of
inv([Q^T x, Q^T v]) (so b a = 1), z = b (m - Hm x) / sv = whitened along residual (unit variance = sigma_v; true crossing in |z| <= sqrt3).
Cavity of hit i (everything except the module's own measurements): forward K3a state before module i (stored) fused with the outside-in state before module i
  fuse 'scalar': precision-weighted combination of the two predicted along coordinates (variance h C h^T with h = b Hm)   fuse '5d': information-form fusion of the two 5-parameter states.
EP step as in boxfast (table moments, site lam' = 1/vt - 1/c, s' = (mt/vt - zc/c)/lam') then the module's lower-hit measurement becomes
  m' = m - a sv s',  R' = R + sv^2 (1/lam' - 1) a a^T   (along variance sv^2/lam' and shift: z - s' = b (m' - Hm x)/sv)  and the usual Kalman update follows.
modes: 'inline'  = the outside-in pass applies the step at every module while it runs (cavity: forward state of the Gaussian K3a + its own sequential state), no extra pass;
       'pass2'   = literal reading: Gaussian outside-in pass stores its pre-update states, all sites from those, then one extra outside-in pass with the sites."""
import numpy as np

import common as K
import fitlib as FL
import kfimp as M
import bflib as B

R3 = B.R3
PRE = (0.08, 8.0)


def build_steps2(Hh, Ch, Rh, si, isps, q, bs_floor=2.5e-7):
    """kfimp.build_steps (no scat_unc) with the along-coordinate info of every real hit: steps[i]['ext'][k] = None | dict(a, b, sv) for measurement k"""
    steps = []
    for i in range(si.max() + 1):
        idx = np.where(si == i)[0]
        meas, ext, s_lo = [], [], None
        for j in idx:
            Cj = Ch[j] + bs_floor * np.eye(3)
            s = M.find_s(q, Hh[j], np.linalg.inv(Cj))
            t = M.tang(q, s)
            t = t / np.linalg.norm(t)
            e1 = np.cross(t, [0.0, 0.0, 1.0])
            if np.linalg.norm(e1) < 1e-3:
                e1 = np.cross(t, [1.0, 0.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(t, e1)
            Q = np.stack([e1, e2], 1)
            meas.append((Q.T @ (Hh[j] - M.hpos(q, s)), Q.T @ M.jac(q, s), Q.T @ Cj @ Q))
            if isps[j]:
                ext.append(None)
            else:
                lam, V = np.linalg.eigh(Ch[j])
                v, x = V[:, 2], V[:, 1]
                Aq = np.stack([Q.T @ x, Q.T @ v], 1)
                ext.append(dict(a=Q.T @ v, b=np.linalg.inv(Aq)[1], sv=float(np.sqrt(lam[2]))))
            if s_lo is None:
                s_lo = s
        steps.append(dict(meas=meas, ext=ext, s=s_lo, radl=Rh[idx[0]], z=Hh[idx[0]][2]))
    return steps


def kf(steps, q, beam, oi, qfix, pre, ms=1.0, sig_beam=1e-3, hook=None, store=None):
    """port of kfimp.run_kf for mode 'filter' (oi False, no pre) and 'oi' (pre given), pn on.  store: list filled with (x, C) before each module's update (index = module);
    hook(i, x, C, steps[i]) -> (m', R') for the lower hit of module i (called with the state before the module's update).  -> perigee params (q + x), covariance diagonal"""
    n = len(steps)
    ptot_f = lambda qq: 0.3 * 3.8 / (100 * max(abs(qq[0]), 1e-7)) * np.sqrt(1 + qq[4] ** 2)
    use_state = qfix is None
    qsrc = lambda x_: (q + x_) if use_state else qfix

    def Qk(i, qs):
        G = M.kink_G(q, steps[i]["s"])
        th = M.theta_of(steps[i], qs, ms)
        return th * th * (G @ G.T)

    def Qpre(qs):
        G = M.kink_G(q, pre[1])
        xx = pre[0] * np.sqrt(1 + qs[4] ** 2)
        th = np.sqrt(ms) * 0.0136 / ptot_f(qs) * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
        return th * th * (G @ G.T)

    sb = beam and not oi
    C = M.prior(sb, sig_beam)
    if sb:
        C[2, 2] = sig_beam ** 2
    x = np.array([0.0, 0.0, -q[2] if sb else 0.0, 0.0, 0.0])
    order = list(range(n))[::-1] if oi else list(range(n))
    if store is not None:
        store.extend([None] * n)
    for pos, i in enumerate(order):
        if store is not None:
            store[i] = (x.copy(), C.copy())
        for k, (m, Hm, R) in enumerate(steps[i]["meas"]):
            if hook is not None and steps[i]["ext"][k] is not None:
                m, R = hook(i, x, C, steps[i])
            S = R + Hm @ C @ Hm.T
            Kg = C @ Hm.T @ np.linalg.inv(S)
            x = x + Kg @ (m - Hm @ x)
            C = 0.5 * ((np.eye(5) - Kg @ Hm) @ C + ((np.eye(5) - Kg @ Hm) @ C).T)
        if oi:
            Qi = Qk(i - 1, qsrc(x)) if i > 0 else np.zeros((5, 5))
        else:
            Qi = Qk(i, qsrc(x)) if pos < n - 1 else np.zeros((5, 5))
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


def site(fx, xb, Cb, stp, T, fuse, ctab=None):
    """EP site of the lower hit of one module from the forward state fx = (x, C) and the outside-in state (xb, Cb), both before the module -> (lam', s', zc, c)
    fuse: 'scalar' precision-weighted combination of the two predicted along coordinates (own module not included); '5d' information-form fusion of the two states (own module not included);
          '5d+own' = '5d' then the module's measurements except the lower hit's along term (across, bend): the cavity = everything but the along site;
          'smean' = mean of 'scalar', variance from the cavity table value ctab (whitened along units)"""
    m, Hm, R = stp["meas"][0]
    info = stp["ext"][0]
    b, sv = info["b"], info["sv"]
    hv = b @ Hm
    xf, Cf = fx
    if fuse in ("scalar", "smean"):
        zf, vf = b @ (m - Hm @ xf), hv @ Cf @ hv
        zb, vb = b @ (m - Hm @ xb), hv @ Cb @ hv
        var = 1.0 / (1.0 / vf + 1.0 / vb)
        zeta = var * (zf / vf + zb / vb)
        if fuse == "smean":
            var = ctab * sv ** 2
    else:
        If, Ib = np.linalg.inv(Cf), np.linalg.inv(Cb)
        Cc = np.linalg.inv(If + Ib)
        xc = Cc @ (If @ xf + Ib @ xb)
        if fuse == "5d+own":
            for k, (mk, Hk, Rk) in enumerate(stp["meas"]):
                if k == 0:
                    Rk = Rk + 1e4 * np.outer(info["a"], info["a"])  # along information of the hit removed
                Kg = Cc @ Hk.T @ np.linalg.inv(Rk + Hk @ Cc @ Hk.T)
                xc = xc + Kg @ (mk - Hk @ xc)
                Cc = 0.5 * ((np.eye(5) - Kg @ Hk) @ Cc + ((np.eye(5) - Kg @ Hk) @ Cc).T)
        zeta, var = b @ (m - Hm @ xc), hv @ Cc @ hv
    zc, c = zeta / sv, var / sv ** 2
    mt, vt = B.lut_moments(np.array([zc]), np.array([c]), R3, T) if T is not None else B.moments(np.array([zc]), np.array([c]), R3)
    mt, vt = float(mt[0]), float(vt[0])
    ln = max(1.0 / vt - 1.0 / c, 0.0)
    sn = (mt / vt - zc / c) / ln if ln > 1e-9 else 0.0
    return ln, sn, zc, c


def apply_site(m, R, info, ln, sn):
    lam = max(ln, 1e-6)
    return m - info["a"] * info["sv"] * sn, R + info["sv"] ** 2 * (1.0 / lam - 1.0) * np.outer(info["a"], info["a"])


_LUTS = {}


def lut_for(bmin):
    if bmin is None:
        return None
    if bmin not in _LUTS:
        _LUTS[bmin] = B.make_lut(0.25, 0.25, bmin=bmin)
    return _LUTS[bmin]


def run_k4c(Hh, Ch, Rh, si, isps, q, beam, variants, T, ctab=None, ms=1.0):
    """variants: list of dict(mode 'k4c' | 'inline' | 'pass2', fuse, lut) -> params [len(variants), 5]; the forward K3a pass runs once"""
    steps = build_steps2(Hh, Ch, Rh, si, isps, q)
    ri = {i: k for k, i in enumerate(sorted(i for i, st in enumerate(steps) if st["ext"][0] is not None))}  # module -> index of the real hit (order of the cavity table)
    fw = []
    qf, _ = kf(steps, q, beam, False, None, None, ms, store=fw)
    out = []
    for v in variants:
        Tv = lut_for(v.get("lutb", 0.25))
        if v["mode"] == "k4c":
            qo, _ = kf(steps, q, beam, True, qf, PRE, ms)
        elif v["mode"] == "inline":
            def hook(i, x, C, stp):
                m, Hm, R = stp["meas"][0]
                return apply_site(m, R, stp["ext"][0], *site(fw[i], x, C, stp, Tv, v["fuse"], None if ctab is None else ctab[ri[i]])[:2])
            qo, _ = kf(steps, q, beam, True, qf, PRE, ms, hook=hook)
        else:  # pass2: Gaussian outside-in pass stores its states, sites for all hits, second pass applies them
            bw = []
            kf(steps, q, beam, True, qf, PRE, ms, store=bw)
            sites = {}
            for i, st in enumerate(steps):
                if st["ext"][0] is not None:
                    sites[i] = site(fw[i], bw[i][0], bw[i][1], st, Tv, v["fuse"], None if ctab is None else ctab[ri[i]])[:2]
            hook = lambda i, x, C, stp: apply_site(*stp["meas"][0][::2], stp["ext"][0], *sites[i])
            qo, _ = kf(steps, q, beam, True, qf, PRE, ms, hook=hook)
        out.append(FL.params(Hh, qo))
    return np.array(out), FL.params(Hh, qf)


def kf_rts(steps, q, beam, pre=PRE, ms=1.0, sig_beam=1e-3, hook=None):
    """port of kfimp.run_kf mode 'rts' (K4: forward filter with pre-first-stub kink and beam prior, Rauch-Tung-Striebel smoother back to the beam-line segment, process noise with the state's own pT)
    -> perigee params (q + smoothed start state), list of smoothed states per filter point (index 0 = beam-line segment when pre is given, then modules)"""
    n = len(steps)
    ptot_f = lambda qq: 0.3 * 3.8 / (100 * max(abs(qq[0]), 1e-7)) * np.sqrt(1 + qq[4] ** 2)

    def Qk(i, qs):
        G = M.kink_G(q, steps[i]["s"])
        th = M.theta_of(steps[i], qs, ms)
        return th * th * (G @ G.T)

    def Qpre(qs):
        G = M.kink_G(q, pre[1])
        xx = pre[0] * np.sqrt(1 + qs[4] ** 2)
        th = np.sqrt(ms) * 0.0136 / ptot_f(qs) * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
        return th * th * (G @ G.T)

    C = M.prior(beam, sig_beam)
    if beam:
        C[2, 2] = sig_beam ** 2
    x = np.array([0.0, 0.0, -q[2] if beam else 0.0, 0.0, 0.0])
    seg = []
    if pre is not None:
        Qp = Qpre(q + x)
        seg.append((x.copy(), C.copy(), Qp))
        C = C + Qp
    for pos in range(n):
        for k, (m, Hm, R) in enumerate(steps[pos]["meas"]):
            if hook is not None and steps[pos]["ext"][k] is not None:
                m, R = hook(pos, steps[pos])
            S = R + Hm @ C @ Hm.T
            Kg = C @ Hm.T @ np.linalg.inv(S)
            x = x + Kg @ (m - Hm @ x)
            C = 0.5 * ((np.eye(5) - Kg @ Hm) @ C + ((np.eye(5) - Kg @ Hm) @ C).T)
        Qi = Qk(pos, q + x) if pos < n - 1 else np.zeros((5, 5))
        seg.append((x.copy(), C.copy(), Qi))
        C = C + Qi
    xs = seg[-1][0]
    out = [None] * len(seg)
    out[-1] = xs
    for j in range(len(seg) - 2, -1, -1):
        xf, Cf, Qj = seg[j]
        A = np.linalg.solve((Cf + Qj).T, Cf.T).T
        xs = xf + A @ (xs - xf)
        out[j] = xs
    return q + out[0], out


def run_rts(Hh, Ch, Rh, si, isps, q, beam, variants, ctab, ms=1.0):
    """K4 (RTS) and EP on it: cavity of every real hit from the table (variance c; mean zc = z (1 + c) with z the whitened along residual of the smoothed track at the module, as boxfast 'tab'),
    sites -> second K4 pass with the modified measurements.  variants: dict(mode 'rts' | 'rts+ep', lutb)"""
    steps = build_steps2(Hh, Ch, Rh, si, isps, q)
    ri = {i: k for k, i in enumerate(sorted(i for i, st in enumerate(steps) if st["ext"][0] is not None))}
    q1, xs = kf_rts(steps, q, beam, ms=ms)
    out = []
    for v in variants:
        if v["mode"] == "rts":
            out.append(FL.params(Hh, q1))
            continue
        T = lut_for(v.get("lutb", 0.25))
        sites = {}
        for i, st in enumerate(steps):
            if st["ext"][0] is None:
                continue
            m, Hm, R = st["meas"][0]
            info = st["ext"][0]
            z = float(info["b"] @ (m - Hm @ xs[i + 1])) / info["sv"]
            c = float(ctab[ri[i]])
            zc = z * (1.0 + c)
            mt, vt = (B.lut_moments(np.array([zc]), np.array([c]), R3, T) if T is not None else B.moments(np.array([zc]), np.array([c]), R3))
            mt, vt = float(mt[0]), float(vt[0])
            ln = max(1.0 / vt - 1.0 / c, 0.0)
            sites[i] = (ln, (mt / vt - zc / c) / ln if ln > 1e-9 else 0.0)
        if v["mode"] == "rts+oi":  # second pass = outside-in filter (as K4c) with the sites; pT of the process noise from the smoothed pass-1 state
            hook = lambda i, x, C, stp: apply_site(stp["meas"][0][0], stp["meas"][0][2], stp["ext"][0], *sites[i])
            q2, _ = kf(steps, q, beam, True, q1, PRE, ms, hook=hook)
        else:
            hook = lambda i, stp: apply_site(stp["meas"][0][0], stp["meas"][0][2], stp["ext"][0], *sites[i])
            q2, _ = kf_rts(steps, q, beam, ms=ms, hook=hook)
        out.append(FL.params(Hh, q2))
    return np.array(out)
