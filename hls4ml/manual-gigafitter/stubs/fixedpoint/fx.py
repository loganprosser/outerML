"""manual-gigafitter/stubs/fixedpoint: numpy fixed-point emulation of the gigafit on stubs (same algorithm as ../../gf.py + ../gfs.py: FastFit seed, 2 error-weighted Gauss-Newton
steps with one arc length per hit eliminated, beam-line row in beam mode).  Vectorised over tracks.
Quantisation (cfg[class] = total signed width W, None = float): round-half-up to <W, I> (W bits incl. sign, I integer bits, F = W - 1 - I), saturation counted.
  I is set per entry (per matrix element / vector component / step) from a profile run in float on a separate sample (max |x| over the profile sample, PQ = 100, I = floor(log2) + 1 + GUARD, GUARD = 2 headroom bits), as the
  CMS firmware uses one base per variable; the scan variable is the width W of a class (all its entries share W).
  Functions: sin/cos/sinc/cos(u)/g(u) = LUT with 2^A cells + linear interpolation (1 multiply), 1/x = LUT on the mantissa (exponent by leading-zero shift) + nr Newton steps.
  Jacobi scaling for the solve = shift by a power of two (no LUT); solve = LDL^T (no square roots).  Seed (FastFit) internals are float: only its outputs are quantised.
  With cfg all None and cfg['lut'] None every formula is the float one: reproduces ../rows_*.npz (check.py)."""
import math
import os

import numpy as np

K_FF, BS, NS = 0.003 * 3.811, 1e-3, 6
CLASSES = ["hit", "arg", "pos", "res", "W", "J", "WJ", "N", "schur", "sN", "piv", "L", "y", "dp", "par", "s", "out"]
PQ, GUARD = float(os.environ.get("FX_PQ", 100.0)), int(os.environ.get("FX_GUARD", 2))
# CMS DTC stub format (TrackTrigger/Setup_cfi.py TMTT: WidthR 12 (r - 55 cm), WidthPhi 15 (w.r.t. region centre), WidthZ 14; ranges from Setup.cc / TrackerTFP DataFormats.cc, base = range / 2^width,
# the power-of-two rounding of the CMS base is not applied)
MAXRPHI = max(abs(112.7 - 55), abs(21.8 - 55))
R_RANGE, Z_RANGE = 2 * MAXRPHI, 2 * 270.0
PHI_RANGE = 2 * math.pi / 9 + 2 * (2.99792458 * 3.81120228767 / 2000) / 2.0 * MAXRPHI
CMS_IN = (12, 15, 14)
# TTTrack word (DataFormats/L1TrackTrigger TTTrack_TrackWord.h): output formats (width, half range): rinv(kappa) 15 / 0.006, phi0 12 / 0.7853981696 (rel. sector centre), d0 13 / 16, z0 12 / 20.46912512, tanl 16 / 8
CMS_OUT = {0: (15, 0.006), 1: (12, 0.7853981696), 2: (13, 16.0), 3: (12, 20.46912512), 4: (16, 8.0)}


def wrap(a):
    return np.remainder(a + math.pi, 2 * math.pi) - math.pi


def rnd(x, F):
    s = 2.0 ** F
    return np.floor(x * s + 0.5) / s


class Emu:
    def __init__(self, cfg, prof=None, record=False, acc=None):
        self.cfg, self.prof, self.record = cfg, prof, record
        self.lut = cfg.get("lut") or None  # None = float functions, else dict(A_trig, F_trig, A_rcp, F_rcp, nr, interp)
        self.step = 0
        self.rec, self.sat_trk = {}, None
        self.acc = acc if acc is not None else {}
        for k in ("nsat", "nel", "cls"):
            self.acc.setdefault(k, {})
        self.acc.setdefault("trk", 0)
        self.acc.setdefault("n", 0)
        self._lutc = {}

    # ---- quantiser ----
    def q(self, name, tag, x, lead=1, m=None):
        key = (name, tag, self.step)
        if self.record:
            a = np.abs(np.where(np.isfinite(x), x, np.nan))
            if lead == 2:
                a = a[m > 0]
            pq = (np.nanmax(a, axis=0) if PQ >= 100 else np.nanpercentile(a, PQ, axis=0)) if a.size else np.zeros(a.shape[1:])
            self.rec[key] = pq
        W = self.cfg.get(name)
        if W is None:
            return x
        fmt = self.cfg.get("fmt", "fixed")
        if fmt != "fixed":  # floating point / block floating point: W = mantissa bits incl. sign, exponent per value ('fp'), per hit ('bhit') or per track ('btrack'); no saturation
            a = np.abs(x)
            if fmt == "fp":
                m = a
            else:
                ax = tuple(range(lead if fmt == "bhit" and lead == 2 else 1, x.ndim)) if fmt == "bhit" else tuple(range(1, x.ndim))
                if fmt == "bhit" and lead == 1:
                    ax = tuple(range(1, x.ndim))
                m = np.max(np.where(np.isfinite(a), a, 0), axis=ax, keepdims=True) if ax else a
            with np.errstate(all="ignore"):
                e = np.where(m > 0, np.floor(np.log2(np.where(m > 0, m, 1.0))) + 1, 0.0)
            s = 2.0 ** (W - 1 - e)
            return np.where(np.isfinite(x), np.floor(x * s + 0.5) / s, x)
        pq = np.asarray(self.prof[key])
        I = np.where(pq > 0, np.floor(np.log2(np.maximum(pq, 1e-300))) + 1 + GUARD, -40.0)
        F = W - 1 - I
        s = 2.0 ** F
        lim = 2.0 ** I
        y = np.floor(x * s + 0.5) / s
        bad = (y >= lim) | (y < -lim)
        if lead == 2:
            bad = bad & (m > 0).reshape(m.shape + (1,) * (bad.ndim - 2))
        self._count(name, bad, lead)
        return np.clip(y, -lim, lim - 1 / s)

    def _count(self, name, bad, lead=1):
        A = self.acc
        A["nsat"][name] = A["nsat"].get(name, 0) + int(bad.sum())
        A["nel"][name] = A["nel"].get(name, 0) + bad.size
        t = bad.reshape(len(bad), -1).any(1)
        self.sat_trk = t if self.sat_trk is None else (self.sat_trk | t)
        A["cls"][name] = A["cls"].get(name, 0) + int(t.sum())

    # ---- function tables ----
    def _nodes(self, fn, lo, hi, A, F):
        k = (fn.__name__, lo, hi, A, F)
        if k not in self._lutc:
            self._lutc[k] = rnd(fn(lo + (hi - lo) / 2 ** A * np.arange(2 ** A + 1)), F)
        return self._lutc[k]

    def lutf(self, fn, x, lo, hi, A, F):
        n = 2 ** A
        st = (hi - lo) / n
        y = self._nodes(fn, lo, hi, A, F)
        t = (np.clip(x, lo, hi - 1e-12) - lo) / st
        i = np.clip(np.floor(t).astype(int), 0, n - 1)
        if self.lut["interp"]:
            return y[i] + (y[i + 1] - y[i]) * (t - i)
        return rnd(fn(lo + (i + 0.5) * st), F)

    def trig(self, a):
        L = self.lut
        a = wrap(a)
        return (self.lutf(np.cos, a, -math.pi, math.pi, L["A_trig"], L["F_trig"]), self.lutf(np.sin, a, -math.pi, math.pi, L["A_trig"], L["F_trig"]))

    def rcp(self, x):
        """1 / x"""
        if self.lut is None:
            with np.errstate(all="ignore"):
                return 1.0 / x
        L = self.lut
        ok = x > 0
        xs = np.where(ok, x, 1.0)
        e = np.floor(np.log2(xs))
        m = xs / 2.0 ** e
        y = self.lutf(_inv, m, 1.0, 2.0, L["A_rcp"], L["F_rcp"])
        for _ in range(L["nr"]):
            y = rnd(y * (2 - m * y), L["F_rcp"])
        return np.where(ok, y / 2.0 ** e, np.nan)

    # ---- helix (gf.helix) ----
    def helix(self, p, s, mk):
        k, f, d, z0, tl = (p[:, i:i + 1] for i in range(5))
        L = self.lut
        if L is None:
            u = k * s / 2
            ch = s * np.sinc(u / math.pi)
            a = f + u
            ca, sa = np.cos(a), np.sin(a)
            cf, sf = np.broadcast_to(np.cos(f), s.shape), np.broadcast_to(np.sin(f), s.shape)
            with np.errstate(all="ignore"):
                dch = np.where(np.abs(u) < 1e-3, -k * s ** 3 / 12, (s * np.cos(u) - ch) / k)
            c2, s2 = np.cos(f + 2 * u), np.sin(f + 2 * u)
        else:
            u = self.q("arg", "u", k * s / 2, 2, mk)
            ua = self.q("arg", "a", f + u, 2, mk)
            u2 = self.q("arg", "a2", f + 2 * u, 2, mk)
            A, F, UM = L["A_trig"], L["F_trig"], 0.8
            ch = s * self.lutf(_sinc, u, -UM, UM, A, F)
            dch = s * s * self.lutf(_g, u, -UM, UM, A, F + 3)
            ca, sa = self.trig(ua)
            cf, sf = (np.broadcast_to(v, s.shape) for v in self.trig(f))
            c2, s2 = self.trig(u2)
            ch, dch = self.q("pos", "ch", ch, 2, mk), self.q("pos", "dch", dch, 2, mk)
        P = np.stack([d * sf + ch * ca, -d * cf + ch * sa, z0 + tl * s], -1)
        z, o = np.zeros_like(s), np.ones_like(s)
        Jp = np.stack([np.stack([dch * ca - ch * sa * s / 2, d * cf - ch * sa, sf, z, z], -1),
                       np.stack([dch * sa + ch * ca * s / 2, d * sf + ch * ca, -cf, z, z], -1),
                       np.stack([z, z, z, o, s], -1)], -2)
        Js = np.stack([c2, s2, np.broadcast_to(tl, s.shape)], -1)
        if L is not None:
            P = self.q("pos", "P", P, 2, mk)
            Jp, Js = self.q("J", "Jp", Jp, 2, mk), self.q("J", "Js", Js, 2, mk)
        return P, Jp, Js

    # ---- normal equations (gf.normal + gfs beam row) ----
    def normal(self, p, s, h, W, mk, beam):
        q, m3 = self.q, mk[..., None]
        P, Jp, Js = self.helix(p, s, mk)
        r = q("res", "r", (h - P) * m3, 2, mk)
        WJp = q("WJ", "WJp", W @ Jp, 2, mk)
        WJs = q("WJ", "WJs", (W @ Js[..., None])[..., 0], 2, mk)
        Jt = Jp.swapaxes(-1, -2)
        Npp = q("N", "Npp", (Jt @ WJp * mk[..., None, None]).sum(1), 1)
        Nps = q("N", "Nps", (Jt @ WJs[..., None])[..., 0] * m3, 2, mk)
        Nss = q("N", "Nss", (Js * WJs).sum(-1) * mk + (1 - mk), 2, mk)
        Wr = q("WJ", "Wr", (W @ r[..., None])[..., 0], 2, mk)  # W r once, then bp = Jp^T (W r) and bs = Js . (W r)
        bp = q("N", "bp", (Jt @ Wr[..., None])[..., 0].sum(1), 1)
        bs = q("N", "bs", (Js * Wr).sum(-1), 2, mk)
        inv = q("schur", "inv", self.rcp(Nss), 2, mk)
        tmp = q("schur", "tmp", Nps * inv[..., None], 2, mk)
        Np = Npp - (Nps[..., :, None] * tmp[..., None, :]).sum(1)
        bp = bp - (tmp * bs[..., None]).sum(1)
        if beam:
            Np = Np.copy()
            Np[:, 2, 2] += 1 / BS ** 2
            bp = bp.copy()
            bp[:, 2] -= p[:, 2] / BS ** 2
        return q("schur", "Np", Np, 1), q("schur", "bp", bp, 1), Nps, bs, inv

    def solve(self, N, b):
        """N x = b: power-of-two Jacobi scaling, LDL^T, forward / backward substitution -> x"""
        q, B = self.q, len(N)
        dg = np.diagonal(N, axis1=1, axis2=2)
        with np.errstate(all="ignore"):
            e = np.rint(np.log2(np.where(dg > 0, dg, 1.0)) / 2)
        d = 2.0 ** -e
        Ns = q("sN", "Ns", d[:, :, None] * N * d[:, None, :], 1)
        bb = q("y", "b", d * b, 1)
        D, rD, L = [], [], np.zeros((B, 5, 5))
        for j in range(5):
            Dj = q("piv", f"D{j}", Ns[:, j, j] - sum((L[:, j, k] ** 2 * D[k] for k in range(j)), 0.0), 1)
            D.append(Dj)
            rD.append(q("piv", f"r{j}", self.rcp(Dj), 1))
            for i in range(j + 1, 5):
                v = Ns[:, i, j] - sum((L[:, i, k] * L[:, j, k] * D[k] for k in range(j)), 0.0)
                L[:, i, j] = q("L", f"{i}{j}", v * rD[j], 1)
        y = []
        for i in range(5):
            y.append(q("y", f"y{i}", bb[:, i] - sum((L[:, i, k] * y[k] for k in range(i)), 0.0), 1))
        z = [q("y", f"z{i}", y[i] * rD[i], 1) for i in range(5)]
        x = [None] * 5
        for i in range(4, -1, -1):
            x[i] = q("y", f"x{i}", z[i] - sum((L[:, k, i] * x[k] for k in range(i + 1, 5)), 0.0), 1)
        return q("dp", "dp", d * np.stack(x, 1), 1)

    def gn(self, p, s, h, W, mk, beam):
        Np, bp, Nps, bs, inv = self.normal(p, s, h, W, mk, beam)
        dp = self.solve(Np, bp)
        self.step += 1
        return self.q("par", "p", p + dp, 1), self.q("s", "s", s + (bs - (Nps * dp[:, None, :]).sum(-1)) * inv * mk, 2, mk)


def _inv(x):
    return 1.0 / x


def _sinc(u):
    return np.sinc(u / math.pi)


def _g(u):
    with np.errstate(all="ignore"):
        return np.where(np.abs(u) < 1e-6, -u / 6, (np.cos(u) - np.sinc(u / math.pi)) / (2 * u))


# ---- seed (gf.seed), float ----
def seed(h, mk):
    x, y = h[..., 0], h[..., 1]
    A = np.stack([x, y, np.ones_like(x)], -1) * mk[..., None]
    At = A.swapaxes(1, 2)
    with np.errstate(all="ignore"):
        abc = np.linalg.solve(At @ A + 1e-300 * np.eye(3), -(At @ ((x * x + y * y) * mk)[..., None]))[..., 0]
        xc, yc = -abc[:, 0] / 2, -abc[:, 1] / 2
        R = np.sqrt(xc * xc + yc * yc - abc[:, 2])
        th = np.arctan2(y - yc[:, None], x - xc[:, None])
        nv = mk.sum(1).astype(int)
        last = th[np.arange(len(th)), nv - 1]
        sig = np.where(wrap(last - th[:, 0]) < 0, -1.0, 1.0)
        s = sig[:, None] * R[:, None] * wrap(th - np.arctan2(-yc, -xc)[:, None]) * mk
        S = np.stack([mk, s], -1)
        St = S.swapaxes(1, 2)
        dz, tl = np.linalg.solve(St @ S, St @ (h[..., 2] * mk)[..., None])[..., 0].T
        c = np.stack([xc, yc], 1)
        p0 = c - R[:, None] * c / np.linalg.norm(c, axis=1, keepdims=True)
        t = np.stack([p0[:, 1] - yc, xc - p0[:, 0]], 1) / R[:, None]
        mean = (h[..., :2] * mk[..., None]).sum(1) / mk.sum(1, keepdims=True)
        t = np.where(((t * (mean - p0)).sum(1) > 0)[:, None], t, -t)
        f0 = np.arctan2(t[:, 1], t[:, 0])
        cp = c - p0
        k = np.where(t[:, 0] * cp[:, 1] - t[:, 1] * cp[:, 0] > 0, 1.0, -1.0) / R
        d = p0[:, 0] * np.sin(f0) - p0[:, 1] * np.cos(f0)
        p = np.stack([k, f0, d, dz, tl], 1)
        pts = np.concatenate([np.stack([d * np.sin(f0), -d * np.cos(f0)], 1)[:, None], h[..., :2]], 1)
        return p, np.cumsum(np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1) * mk, 1)


# ---- inputs ----
def prepare(D, ver="hl", rotate=True):
    """npz dump -> arrays in the sector frame: raw stub positions (r, phi, z), Lorentz shift table value, weights W = U diag(1/lam) U^T (rotated), mask, sector centre"""
    hr, hl, mk = D["hr"], D["hl"], D["mk"]
    zc = (hr[..., 0] + 1j * hr[..., 1]) * mk
    cen = 2 * math.pi / 9 * np.rint(np.angle(zc.sum(1)) * 9 / (2 * math.pi)) if rotate else np.zeros(len(mk))
    rot = np.exp(-1j * cen)[:, None]
    def rotxy(a):
        c = (a[..., 0] + 1j * a[..., 1]) * rot
        return np.stack([c.real, c.imag, a[..., 2]], -1)
    hr_s, hl_s = rotxy(hr), rotxy(hl)
    U = D["U"].copy()
    # rotate the module axes (columns of U) by -cen about z, then W = U diag(1/lam) U^T
    Rz = np.zeros((len(cen), 1, 3, 3))
    Rz[:, 0, 0, 0], Rz[:, 0, 0, 1], Rz[:, 0, 1, 0], Rz[:, 0, 1, 1], Rz[:, 0, 2, 2] = np.cos(-cen), -np.sin(-cen), np.sin(-cen), np.cos(-cen), 1
    Ur = Rz @ U
    W = Ur @ (Ur.swapaxes(-1, -2) / D["lam"][..., :, None])
    return dict(hr=hr_s, shift=hl_s - hr_s, W=W, mk=mk, cen=cen)


def hits(E, T):
    """stub input formats (r, phi, z) -> LUT cos/sin -> x, y, z + Lorentz table -> 'hit' class"""
    cfg = E.cfg
    hr, mk = T["hr"], T["mk"]
    if cfg.get("in") is None and E.lut is None:
        return hr + T["shift"]
    r, ph, z = np.hypot(hr[..., 0], hr[..., 1]), np.arctan2(hr[..., 1], hr[..., 0]), hr[..., 2]
    if cfg.get("in") is not None:
        wr, wp, wz = cfg["in"]
        def qin(v, w, rng, off=0.0):
            b = rng / 2 ** w
            y = np.floor((v - off) / b + 0.5)
            E._count("in", ((y >= 2 ** (w - 1)) | (y < -2 ** (w - 1))) & (mk > 0))
            return np.clip(y, -2 ** (w - 1), 2 ** (w - 1) - 1) * b + off
        r, ph, z = qin(r, wr, R_RANGE, 55.0), qin(ph, wp, PHI_RANGE), qin(z, wz, Z_RANGE)
    if E.lut is None:
        x = np.stack([r * np.cos(ph), r * np.sin(ph), z], -1)
    else:
        cs, sn = E.trig(ph)
        x = np.stack([r * cs, r * sn, z], -1)
    sh = T["shift"] if cfg.get("lor_F") is None else rnd(T["shift"], cfg["lor_F"])  # Lorentz table entries (default 2^-14 cm = 0.6 um)
    return E.q("hit", "h", (x + sh) * mk[..., None], 2, mk)


def fit(cfg, T, beam, prof=None, record=False, E=None, nstep=2):
    """-> perigee p [B,5] in the sector frame, emulator (rec / saturation counters)"""
    E = E or Emu(cfg, prof, record)
    E.step = 0
    mk = T["mk"]
    h = hits(E, T)
    p, s = seed(h, mk)
    p = E.q("par", "p", p, 1)
    s = E.q("s", "s", s, 2, mk)
    W = E.q("W", "W", T["W"], 2, mk)
    for _ in range(nstep):
        p, s = E.gn(p, s, h, W, mk, beam)
    if cfg.get("out") is not None:
        if cfg["out"] == "cms":
            o = p.copy()
            for i, (w, hr_) in CMS_OUT.items():
                st = 2 * hr_ / 2 ** w
                E._count("out", (np.abs(p[:, i]) >= hr_), 1)
                o[:, i] = np.clip(np.floor(p[:, i] / st + 0.5), -2 ** (w - 1), 2 ** (w - 1) - 1) * st
            p = o
        else:
            p = E.q("out", "p", p, 1)
    E.acc.setdefault("flags", []).append(np.zeros(len(p), bool) if E.sat_trk is None else E.sat_trk.copy())
    E.acc["trk"] += 0 if E.sat_trk is None else int(E.sat_trk.sum())
    E.acc["n"] += len(p)
    return p, E


def params(p, cen):
    """sector-frame perigee -> (c, eta, phi, d0, z0) global (as gfs.params)"""
    return np.stack([-p[:, 0] / K_FF, np.arcsinh(p[:, 4]), wrap(p[:, 1] + cen), -p[:, 2], p[:, 3]], 1)


def run(cfg, T, beam, prof=None, chunk=20000):
    """-> params (c, eta, phi, d0, z0) [N,5] global frame, acc (saturation counters: nsat / nel per class, cls = tracks per class, trk = tracks with any saturation, n = tracks)"""
    acc, out = {}, []
    for i in range(0, len(T["mk"]), chunk):
        Tc = {k: v[i:i + chunk] for k, v in T.items()}
        p, E = fit(cfg, Tc, beam, E=Emu(cfg, prof, False, acc))
        out.append(params(p, Tc["cen"]))
    return np.concatenate(out), acc


def profile(cfg, T, beam):
    """run on the profile sample with the widths off (LUTs as in cfg) -> {(class, tag, step): percentile |x|}"""
    c0 = {k: v for k, v in cfg.items() if k not in CLASSES}
    E = Emu(c0, None, True)
    fit(c0, T, beam, E=E)
    return E.rec
