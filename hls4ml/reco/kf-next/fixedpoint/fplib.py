"""fixedpoint: numpy emulation of K4c, K4 RTS and B1 (boxcheap/bckf.py) with every intermediate class quantised.
Quantisation off (Fmt with empty cfg) reproduces bckf.py (check_off.py).  Classes: Fmt.q(name, value).
Formats per class (cfg[name]):  None = float64 | ('fx', W) signed fixed point, W bits, per-element integer bits from the calibrated range (mb = ceil(log2(max |v|))): lsb = 2^(mb-W+1),
  round to nearest, saturation counted | ('fl', M) floating exponent, M mantissa bits (round to nearest) | ('ab', W, I) one <W,I> for all elements (I = magnitude bits, range +-2^I).
1/x: recip(): table of 2^A mantissa bins (address width A bits) + nr Newton-Raphson steps with nrw fractional bits (CMS firmware style: 1/R rough lookup, 2 - approx R, product)."""
import numpy as np

import kfimp as M
import bckf as BK
import bflib as B
import fitlib as FL

R3 = B.R3
PRE = BK.PRE
SYM = {"C", "Cp", "Q", "GG", "PGG", "Cpinv", "R", "S", "Sinv", "KW", "Rp"}


class Fmt:
    def __init__(self, cfg=None, mb=None, rec=False, recip_cfg=None):
        self.cfg, self.mb, self.rec = cfg or {}, mb or {}, rec
        self.rc = recip_cfg or {}  # {'A': addr bits | None, 'nr': steps, 'nrw': frac bits, 'tw': table word bits}
        self.mx, self.sat, self.cnt, self._p = {}, {}, {}, {}

    def prep(self, name):
        s = self.cfg.get(name)
        if s is None:
            self._p[name] = None
        elif s[0] == "fx":
            mb = np.asarray(self.mb[name], float)
            lsb = 2.0 ** (mb - (s[1] - 1))
            self._p[name] = ("fx", lsb, (2.0 ** (s[1] - 1) - 1) * lsb, -(2.0 ** (s[1] - 1)) * lsb)
        elif s[0] == "ab":
            lsb = 2.0 ** (s[2] - (s[1] - 1))
            self._p[name] = ("fx", lsb, (2.0 ** (s[1] - 1) - 1) * lsb, -(2.0 ** (s[1] - 1)) * lsb)
        else:
            self._p[name] = ("fl", s[1])
        self.sat[name] = 0
        self.cnt[name] = 0
        return self._p[name]

    def q(self, name, v):
        if self.rec:
            a = np.abs(np.asarray(v, float))
            c = self.mx.get(name)
            self.mx[name] = a if c is None else np.maximum(c, a)
            return v
        p = self._p[name] if name in self._p else self.prep(name)
        if p is None:
            return v
        v = np.asarray(v, float)
        if name in SYM and v.ndim == 2:
            v = 0.5 * (v + v.T)
        if p[0] == "fl":
            m, e = np.frexp(v)
            return np.ldexp(np.rint(m * 2.0 ** p[1]) / 2.0 ** p[1], e)
        _, lsb, hi, lo = p
        r = np.rint(v / lsb) * lsb
        s = (r > hi) | (r < lo)
        self.cnt[name] += s.size
        if s.any():
            self.sat[name] += int(s.sum())
            r = np.clip(r, lo, hi)
        return r

    def finish_ranges(self, margin=2.0):
        out = {}
        for k, a in self.mx.items():
            if k in SYM and a.ndim == 2:
                a = np.maximum(a, a.T)
            out[k] = np.clip(np.ceil(np.log2(np.maximum(a * margin, 1e-30))), -60, 60)
        return out

    def recip(self, name, x):
        """1/x, x > 0 (scalar); float if recip_cfg has no 'A'"""
        A = self.rc.get("A")
        if self.rec:
            self.q(name, 1.0 / x)
            return 1.0 / x
        if A is None or not x > 0:
            return self.q(name, 1.0 / x if x != 0 else 9.9e9)
        m, e = np.frexp(float(x))
        idx = np.floor(m * 2.0 ** A)
        tw = self.rc.get("tw", 16)
        r = np.rint(2.0 ** A / (idx + 0.5) * 2.0 ** (tw - 1)) / 2.0 ** (tw - 1)  # table entry in (1, 2], tw bits
        nw = self.rc.get("nrw", 20)
        for _ in range(self.rc.get("nr", 1)):
            t = np.rint((2.0 - m * r) * 2.0 ** nw) / 2.0 ** nw
            r = np.rint(r * t * 2.0 ** nw) / 2.0 ** nw
        return self.q(name, np.ldexp(r, -e))

    def qtab(self, name, T):
        """lookup table entries (array T) as a class with one range (calibrated on the table itself)"""
        if self.rec:
            return T
        if name not in self.mb:
            self.mb[name] = np.ceil(np.log2(max(np.abs(T).max(), 1e-30)))
        return self.q(name, T)

    def satrate(self):
        return {k: (self.sat[k], self.cnt[k]) for k in self.sat if self.cnt.get(k)}


# ------------------------------------------------------------------ steps (reference-helix quantities, as the module tables / stub inputs)
def hits_q(F, Hh, hk):
    """stub position in the DTC-like cylinder format: r, phi, z rounded to a grid (hk = lsb exponents (r, phi, z)) -- cluster position incl. Lorentz shift / bend pseudo-hit"""
    if hk is None:
        return Hh
    r, ph = np.hypot(Hh[:, 0], Hh[:, 1]), np.arctan2(Hh[:, 1], Hh[:, 0])
    g = lambda v, ex: np.rint(v / 2.0 ** ex) * 2.0 ** ex
    r, ph, z = g(r, hk[0]), g(ph, hk[1]), g(Hh[:, 2], hk[2])
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)


def prep_steps(Hh, Ch, Rh, si, isps, q, hk=None):
    """float steps (BK.build_steps2) on stub hits rounded by hits_q, plus per-step GG = G G^T and the pre-kink GG (reference tables)"""
    Hq = hits_q(None, Hh, hk)
    st = BK.build_steps2(Hq, Ch, Rh, si, isps, q)
    for s in st:
        G = M.kink_G(q, s["s"])
        s["GG"] = G @ G.T
    G = M.kink_G(q, PRE[1])
    return st, G @ G.T


def qsteps(F, st, pgg, uw=True):
    """module inputs as classes: m, Hm, R of each measurement; GG.  uw: real-hit measurement in the module-table basis (u = across, unit vector perpendicular to a = Q^T v; w = along coordinate b.m,
    cm along the strip; B = [[a2, -a1]/|a|; b], same update in exact arithmetic) so that the EP site (variance sv^2/lam' added on w only) never causes cancellation; EP tables sv, 1/sv, sv^2"""
    out = []
    for s in st:
        meas, ext = [], []
        for (m, Hm, R), e in zip(s["meas"], s["ext"]):
            if e is not None and uw:
                a = e["a"]
                B_ = np.array([[a[1], -a[0]] / np.hypot(a[0], a[1]), e["b"]])
                m, Hm, R = B_ @ m, B_ @ Hm, B_ @ R @ B_.T
                ext.append(dict(isv=F.q("isv", 1.0 / e["sv"]), sv=F.q("sv", e["sv"]), sv2=F.q("sv2", e["sv"] ** 2)))
            else:
                ext.append(None if e is None else dict(isv=F.q("isv", 1.0 / e["sv"]), sv=F.q("sv", e["sv"]), sv2=F.q("sv2", e["sv"] ** 2)))
            meas.append((F.q("m", m), F.q("Hm", Hm), F.q("R", R)))
        out.append(dict(s, meas=meas, ext=ext, GG=F.q("GG", s["GG"])))
    return out, F.q("PGG", pgg)


# ------------------------------------------------------------------ Kalman core
def inv_small(F, S):
    k = S.shape[0]
    if k == 1:
        return np.array([[F.recip("rdetb", float(S[0, 0]))]])
    det = F.q("det", S[0, 0] * S[1, 1] - S[0, 1] * S[0, 1])
    rd = F.recip("rdet", float(det))
    return F.q("Sinv", np.array([[S[1, 1], -S[0, 1]], [-S[0, 1], S[0, 0]]]) * rd)


def update(F, x, C, m, Hm, R):
    b = "b" if Hm.shape[0] == 1 else ""  # beam-line row (1 row): own classes (shapes differ)
    W = F.q("W" + b, C @ Hm.T)
    S = F.q("S" + b, R + Hm @ W)
    Si = inv_small(F, S)
    res = F.q("res" + b, m - Hm @ x)
    K = F.q("K" + b, W @ Si)
    x = F.q("x", x + F.q("dx", K @ res))
    C = F.q("C", C - F.q("KW", K @ W.T))
    return x, C


def theta2(F, stp, qs, ms):
    th = M.theta_of(stp, qs, ms)
    return F.q("th2", th * th)


def kf(F, steps, pgg, q, beam, oi, qfix, pre, ms=1.0, sig_beam=1e-3, hook=None, rts=False, prior_sd=None):
    """BK.kf (filter / outside-in) and BK.kf_rts (rts=True: pre-kink filter forward + RTS) in one function.  -> (perigee params q + x, xs list for rts)"""
    n = len(steps)
    ptot_f = lambda qq: 0.3 * 3.8 / (100 * max(abs(qq[0]), 1e-7)) * np.sqrt(1 + qq[4] ** 2)
    use_state = qfix is None
    qsrc = lambda x_: (q + x_) if use_state else qfix

    def Qk(i, qs):
        return F.q("Q", theta2(F, steps[i], qs, ms) * steps[i]["GG"])

    def Qpre(qs):
        xx = pre[0] * np.sqrt(1 + qs[4] ** 2)
        th = np.sqrt(ms) * 0.0136 / ptot_f(qs) * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
        return F.q("Q", F.q("th2", th * th) * pgg)

    sb = beam and not oi
    C = M.prior(sb, sig_beam) if prior_sd is None else np.diag(np.asarray(prior_sd, float) ** 2)  # prior_sd: seed-based prior (2026-12-07), centred on the reference helix
    if sb:
        C[2, 2] = sig_beam ** 2
    C = F.q("C", C)
    x = F.q("x", np.array([0.0, 0.0, -q[2] if sb else 0.0, 0.0, 0.0]))
    order = list(range(n))[::-1] if oi else list(range(n))
    seg = []
    if rts and pre is not None:
        Qp = Qpre(q + x)
        seg.append((x.copy(), C.copy(), Qp))
        C = F.q("C", C + Qp)
    for pos, i in enumerate(order):
        for k, (m, Hm, R) in enumerate(steps[i]["meas"]):
            if hook is not None and steps[i]["ext"][k] is not None:
                m, R = hook(i, x, C, steps[i])
            x, C = update(F, x, C, m, Hm, R)
        if oi:
            Qi = Qk(i - 1, qsrc(x)) if i > 0 else np.zeros((5, 5))
        else:
            Qi = Qk(i, qsrc(x)) if pos < n - 1 else np.zeros((5, 5))
        if rts:
            seg.append((x.copy(), C.copy(), Qi))
        C = F.q("C", C + Qi)
    if oi:
        if pre is not None:
            C = F.q("C", C + Qpre(qsrc(x)))
        if beam:
            hb = np.array([[0.0, 0.0, 1.0, 0.0, 0.0]])
            x, C = update(F, x, C, np.array([-q[2]]), hb, np.array([[sig_beam ** 2]]))
        return q + x, None
    if not rts:
        return q + x, None
    xs = seg[-1][0]
    out = [None] * len(seg)
    out[-1] = xs
    for j in range(len(seg) - 2, -1, -1):
        xf, Cf, Qj = seg[j]
        Cp = F.q("Cp", Cf + Qj)
        Ci = F.q("Cpinv", np.linalg.inv(Cp))
        A = F.q("A", Cf @ Ci)
        xs = F.q("xs", xf + A @ F.q("dxs", xs - xf))
        out[j] = xs
    return q + out[0], out


def site(F, stp, xsi, c, T):
    """EP site of one real hit from the table cavity c (bckf.run_rts): -> (ln, sn)"""
    m, Hm, R = stp["meas"][0]
    e0 = stp["ext"][0]
    z = F.q("zres", F.q("resE", (m - Hm @ xsi)[1]) * e0["isv"])
    c = F.q("cav", c)
    ic = F.q("icav", 1.0 / c)
    isg = F.q("isg", 1.0 / np.sqrt(c))
    zc = F.q("zc", z * (1.0 + c))
    s = 1.0 if zc >= 0 else -1.0
    zz = F.q("zz", abs(zc) * isg)
    beta = F.q("beta", R3 * isg)
    e = F.q("e", zz - beta)
    if e < T["emin"]:
        return 0.0, 0.0
    bi = min(max(beta, T["bmin"]), T["bmax"]) - T["bmin"]
    ec = min(max(e, T["emin"]), T["emax"])
    xb, yb = bi / T["dbeta"], (ec - T["emin"]) / T["de"]
    i0, j0 = min(int(xb), len(T["be"]) - 2), min(int(yb), len(T["ee"]) - 2)
    fx, fy = F.q("ifr", xb - i0), F.q("ifr", yb - j0)
    tq, tr = F.qtab("tq", T["q"]), F.qtab("trho", T["rho"])
    g = lambda A: A[i0, j0] * (1 - fx) * (1 - fy) + A[i0 + 1, j0] * fx * (1 - fy) + A[i0, j0 + 1] * (1 - fx) * fy + A[i0 + 1, j0 + 1] * fx * fy
    qq, rho = F.q("tqi", g(tq)), F.q("trhoi", g(tr))
    sg = np.sqrt(c)
    mt = F.q("mt", s * (R3 + sg * qq))
    ln = F.q("ln", max(rho * ic, 0.0))
    if ln <= 1e-9:
        return ln, 0.0
    lsn = F.q("lsn", (mt * (1.0 + rho) - zc) * ic)
    return ln, F.q("sn", lsn * F.recip("iln", float(ln)))


def apply_site(F, stp, ln, sn):
    m, Hm, R = stp["meas"][0]
    e0 = stp["ext"][0]
    lam = max(ln, 1e-6)
    il = F.recip("ilam", lam)
    return F.q("mp", m - np.array([0.0, e0["sv"] * sn])), F.q("Rp", R + np.array([[0.0, 0.0], [0.0, (il - 1.0) * e0["sv2"]]]))


def run_all(F, st, pgg, q, beam, ctab, modes=("k4c", "rts", "b1"), prior_sd=None):
    """steps already as classes (qsteps).  -> dict mode -> perigee vector q + x (5)"""
    n = len(st)
    ri = {i: k for k, i in enumerate(sorted(i for i, s in enumerate(st) if s["ext"][0] is not None))}
    out = {}
    T = BK.lut_for(0.0625)
    if "k4c" in modes:
        qf, _ = kf(F, st, pgg, q, beam, False, None, None, prior_sd=prior_sd)
        qo, _ = kf(F, st, pgg, q, beam, True, qf, PRE, prior_sd=prior_sd)
        out["k4c"] = qo
    if "rts" in modes or "b1" in modes:
        q1, xs = kf(F, st, pgg, q, beam, False, None, PRE, rts=True, prior_sd=prior_sd)
        out["rts"] = q1
        if "b1" in modes:
            sites = {}
            for i, s in enumerate(st):
                if s["ext"][0] is not None:
                    sites[i] = site(F, s, xs[i + 1], float(ctab[ri[i]]), T)
            hook = lambda i, x, C, stp: apply_site(F, stp, *sites[i])
            q2, _ = kf(F, st, pgg, q, beam, True, q1, PRE, hook=hook, prior_sd=prior_sd)
            out["b1"] = q2
    return out
