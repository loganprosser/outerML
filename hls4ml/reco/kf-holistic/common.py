"""kf-holistic: our FPGA-style track fit on the official L1 stubs, FPGA-available inputs only.
Per stub the fit may use only: the stub (lower-sensor cluster position Pin, bend, bend offset), the module id (detId) and per-module geometry constants
(orientation n/x/v axes, sensor separation, Lorentz shift, pitch, strip length, bend window).  The module constants are built from the gun17 dump by
build_tables.py (deterministic per module: per-detId scatter of the Lorentz shift is 0.01 um) - never from the truth.
Stub error model (no offline rechit covariance):  sigma_x = pitch/sqrt12 across the strip, sigma_v = length/sqrt12 along, ~0 along the normal (fitlib adds
a 5 um floor); rotated by the module axes.  Pseudo-hit of the bend: lower (Lorentz corrected) position + separation*n + decoded displacement along x +
the origin-line along v; error sigma_x^2 = (pitch^2/12) + quantisation of the 3/4-bit bend code ((g^2-1)/12 half-strips^2, g = size of the degrade group) [* weight]."""
import os
import sys

import numpy as np

os.environ["L1_SNAP"] = "1"
import fitlib as FL  # noqa: E402
import fits as FT  # noqa: E402
import stubs_lib as SL  # noqa: E402

RADL_PS, RADL_2S = 0.043, 0.0189  # as kf-compare
LEN = {True: 0.1467, False: 5.025}  # cm, strip/macropixel length (TrackFindingTracklet Settings.h:1049-1053)
PITCH = {True: 0.01, False: 0.009}


def decode(detId, barrel):
    """-> subdet, layer, side, rod, ring of an OT detId (barrel TOB subdet 5: layer bits 20-22, side 18-19, rod 10-17; endcap TID subdet 4: wheel 18-21, ring 12-15);
    verified on the data: the stub bend always lies inside the window computed from these fields (build_tables.py)"""
    i = int(detId)
    if barrel:
        return 5, (i >> 20) & 7, (i >> 18) & 3, (i >> 10) & 0xFF, 0
    return 4, (i >> 18) & 0xF, 0, 0, (i >> 12) & 0xF


def groups(ps, w):
    """TTStubAlgorithm_official.cc:131-211 (as stubs_lib.degrade): list of group sizes in order; returns (edges, centres, sizes) over bend -w..w (half-strips)"""
    n_bends = 2 * w + 1
    n_allowed = (8 if ps else 16) - 1
    if n_bends <= n_allowed:
        return list(range(-w, w + 1)), [float(b) for b in range(-w, w + 1)], [1] * n_bends
    small, n_large = n_bends // n_allowed, n_bends % n_allowed
    large, n_small = small + 1, n_allowed - n_large
    gr = [large] * (n_large // 2) + [small] * (n_small // 2)
    if n_large % 2 == 1 and large % 2 == 1:
        gr.append(large)
    elif n_small % 2 == 1 and small % 2 == 1:
        gr.append(small)
    else:
        raise ValueError("DegradeBend logic error")
    gr += [small] * (n_small // 2) + [large] * (n_large // 2)
    bend_of, cen, siz = [], [], []
    up = -w - 1
    for g in gr:
        up += g
        down = up - g + 1
        for b in range(down, up + 1):
            bend_of.append(b)
            cen.append(0.5 * (up + down))
            siz.append(g)
    return bend_of, cen, siz


_GC = {}


def degrade_info(ps, w, bend):
    """bend [half-strips, int] -> (decoded centre [half-strips], group size)"""
    k = (ps, w)
    if k not in _GC:
        b, c, s = groups(ps, w)
        _GC[k] = {bb: (cc, ss) for bb, cc, ss in zip(b, c, s)}
    return _GC[k][int(bend)]


def build_module_table(jobs):
    """per detId constants from the stubs of all muons/collections: x axis (local x oriented), v axis, normal n towards the upper sensor, separation, Lorentz shift
    vector (offline rechit - raw stub position: a per-module constant), ps flag, barrel flag, window w [half-strips]"""
    acc = {}
    for j in jobs:
        for c in (0, 1):
            if c not in j["off"]:
                continue
            for d in j["off"][c]["stubs"]:
                k = d["detId"]
                C = d["Crh"]
                lam, V = np.linalg.eigh(C)
                n, u, v = V[:, 0], V[:, 1], V[:, 2]
                P = d["Pin"]
                dQ = d["Qout"] - P
                if n @ dQ < 0:
                    n = -n
                eps = float(np.sign((dQ @ u) * d["dlx"])) if abs(d["dlx"]) > 1e-6 else 0.0
                a = acc.setdefault(k, dict(n=[], u=[], v=[], xh=[], sep=[], sh=[], ps=d["ps"], barrel=d["barrel"], layer=d["layer"]))
                a["n"].append(n), a["u"].append(u), a["v"].append(v), a["sep"].append(n @ dQ), a["sh"].append(d["Prh"] - P)
                if eps != 0:
                    a["xh"].append(eps * u)  # local-x direction (sign from the stub's own local displacement)
    tab = {}
    for k, a in acc.items():
        n = np.mean(a["n"], 0)
        n /= np.linalg.norm(n)
        v0 = a["v"][0]
        v = np.mean([x if x @ v0 > 0 else -x for x in a["v"]], 0)
        v /= np.linalg.norm(v)
        xs = a["xh"] if a["xh"] else [a["u"][0]]  # no nonzero local displacement seen: orientation irrelevant (bend 0)
        x = np.mean([h if h @ xs[0] > 0 else -h for h in xs], 0)
        x /= np.linalg.norm(x)
        sub, lay, side, rod, ring = decode(k, a["barrel"])
        tab[k] = dict(n=n, x=x, v=v, xspread=float(max(np.linalg.norm(h - xs[0]) for h in xs)), sep=float(np.mean(a["sep"])), shift=np.median(a["sh"], 0), shift_sd=float(np.abs(np.array(a["sh"]) - np.median(a["sh"], 0)).max()), ps=a["ps"], barrel=a["barrel"],
                      layer=a["layer"], w=SL.window(sub, lay, side, rod, ring), nstub=len(a["sep"]))
    return tab


def stub_hits(d, T, lorentz=True, bend=True, bend_w=1.0, bend_quant=True, rd=1.0):
    """one official stub -> list of (position, 3x3 covariance, radl) measurements from the module table only.
    lower hit always; pseudo-hit of the bend if bend (radl 0 = the module's material is attached to the lower hit)"""
    t = T[d["detId"]]
    ps = bool(t["ps"])
    P = d["Pin"] + (t["shift"] if lorentz else 0.0)
    su, sv = PITCH[ps] / np.sqrt(12), LEN[ps] / np.sqrt(12)
    x, v = t["x"], t["v"]
    C = su * su * np.outer(x, x) + sv * sv * np.outer(v, v)
    out = [(P, C, (RADL_PS if ps else RADL_2S) * (1.0 if t["barrel"] else rd))]
    if bend and t["w"] >= 0:
        b_hs = int(round(2 * d["bendFE"]))
        if abs(b_hs) > t["w"]:
            return out  # stub outside the module window: cannot be (checked in build_tables); safe fallback
        cen, g = degrade_info(ps, t["w"], b_hs) if bend_quant else (b_hs, 1)
        dtot = (cen / 2.0 + d["bendOff"]) * PITCH[ps]  # decoded displacement of the upper cluster along local x [cm]
        pos = P + t["sep"] * t["n"] + dtot * x + ((P @ v) * t["sep"] / (P @ t["n"])) * v
        sq2 = (g * g - 1) / 12.0 * (PITCH[ps] / 2) ** 2 if bend_quant else 0.0
        Cu = (su * su + sq2) * bend_w * np.outer(x, x) + 100.0 * np.outer(v, v)
        out.append((pos, Cu, 0.0))
    return out


def assemble(stubs, T, **kw):
    """-> H [n,3], C [n,3,3], R [n], stub index per hit, is_pseudo; hits ordered along the track (lower then its pseudo-hit), stubs by |Pin|"""
    o = np.argsort([np.linalg.norm(s["Pin"]) for s in stubs])
    H, C, R, si, ps_ = [], [], [], [], []
    for i, k in enumerate(o):
        for m, (p, c, r) in enumerate(stub_hits(stubs[k], T, **kw)):
            H.append(p), C.append(c), R.append(r), si.append(i), ps_.append(m == 1)
    return np.array(H), np.array(C), np.array(R), np.array(si), np.array(ps_)


def theta0(radl, z, p, tl, ms=1.0):
    return np.sqrt(ms) * FT.theta0(radl, z, p, tl)


def traj_pre(p, ds, kinks, k0, sm):
    """fits.traj with an extra scattering kink k0 = (bending, dip) at transverse arc length sm [cm] after the perigee point (the material between the beam line and
    the first stub, lumped at radius ~sm); ds[0] is the arc length perigee -> first hit (> sm)"""
    k, f, d, z, tl = p
    P = np.array([d * np.sin(f), -d * np.cos(f), z])
    chord = sm * np.sinc(k * sm / (2 * np.pi))
    P = P + np.array([chord * np.cos(f + k * sm / 2), chord * np.sin(f + k * sm / 2), tl * sm])
    f = f + k * sm
    lam = np.arctan(tl)
    f = f + k0[0] / np.cos(lam)
    tl = np.tan(lam + k0[1])
    out = []
    for i, s in enumerate(ds):
        s = s - sm if i == 0 else s
        chord = s * np.sinc(k * s / (2 * np.pi))
        P = P + np.array([chord * np.cos(f + k * s / 2), chord * np.sin(f + k * s / 2), tl * s])
        f += k * s
        out.append(P)
        if i < len(kinks):
            lam = np.arctan(tl)
            f += kinks[i, 0] / np.cos(lam)
            tl = np.tan(lam + kinks[i, 1])
    return np.array(out)


def gfit(H, C, R, bs=None, ms=1.0, pre=0.0, sm=8.0):
    """fitlib.gfit with an optional scale of theta0^2 (ms) and an optional kink before the first hit (pre = x/X0 of the material between beam line and first stub at
    normal incidence, Highland prior; 0 = none, i.e. kf-compare's G); kinks after each hit but the last (pseudo-hits carry radl 0 -> floor).
    -> params, chi2 (with kink priors), white residual^2 per hit [n], seed pT"""
    from scipy.optimize import least_squares
    w, S, A = FL._w(H, C)
    n, q = len(H), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = theta0(R[:-1], H[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4], ms)
    p_tot = pt * np.sqrt(1 + q[4] ** 2)
    if pre > 0:
        x = pre * np.sqrt(1 + q[4] ** 2)
        th0 = np.sqrt(ms) * 0.0136 / p_tot * np.sqrt(x) * (1 + 0.038 * np.log(x))
        nk = 2 * (n - 1)
        white = lambda v: np.einsum("nij,nj->ni", A, H - traj_pre(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], sm)).ravel()
        pri = lambda v: np.r_[v[5 + n:5 + n + nk] / np.repeat(th, 2), v[5 + n + nk:] / th0]
        x0 = np.r_[q, np.zeros(nk + 2)]
        xs = np.r_[S, np.repeat(th, 2), th0, th0]
    else:
        white = lambda v: np.einsum("nij,nj->ni", A, H - FT.traj(v[:5], v[5:5 + n], v[5 + n:].reshape(-1, 2))).ravel()
        pri = lambda v: v[5 + n:] / np.repeat(th, 2)
        x0 = np.r_[q, np.zeros(2 * (n - 1))]
        xs = np.r_[S, np.repeat(th, 2)]
    res = (lambda v: np.r_[white(v), pri(v)]) if bs is None else (lambda v: np.r_[white(v), pri(v), v[2] / bs])
    g = least_squares(res, x0, method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
    wr = white(g.x).reshape(-1, 3)
    return FL.params(H, g.x[:5]), 2 * g.cost, (wr ** 2).sum(1), pt


def wfit(H, C, bs=None):
    w, S, A = FL._w(H, C, bs)
    n = len(H)
    wr = np.einsum("nij,nj->ni", A, H - FT.traj(w.x[:5], w.x[5:], np.zeros((0, 2)))) if True else None
    return FL.params(H, w.x[:5]), 2 * w.cost, (wr ** 2).sum(1)


def stub_chi2(h_chi, si, ns):
    return np.bincount(si, weights=h_chi, minlength=ns)


def removal(H, C, R, si, bs, ms, chi_tot, h_chi, mode, cut=FL.CUT, pre=0.0):
    """FPGA-style removal judged with the scattering-aware chi2 (G chi2 incl. kink priors) -> keep mask over hits
    mode 'loo': drop the stub whose leave-one-out lowers G chi2 the most, if by > cut (kf-compare robust G, n_stub extra fits)
    mode 'max': drop the stub with the largest chi2 share if chi2 > cut, then refit once and keep the refit only if G chi2 fell by > cut"""
    ns = si.max() + 1
    if chi_tot <= cut or ns < 5:
        return np.ones(len(H), bool)
    if mode == "loo":
        best, bi = np.inf, -1
        for i in range(ns):
            keep = si != i
            try:
                c = gfit(H[keep], C[keep], R[keep], None, ms, pre)[1]
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                continue
            if c < best:
                best, bi = c, i
        return (si != bi) if (bi >= 0 and chi_tot - best > cut) else np.ones(len(H), bool)
    sc = stub_chi2(h_chi, si, ns)
    i = int(np.argmax(sc))
    keep = si != i
    try:
        c = gfit(H[keep], C[keep], R[keep], None, ms, pre)[1]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.ones(len(H), bool)
    return keep if chi_tot - c > cut else np.ones(len(H), bool)


# ---- metrics shared by the report scripts
PT = (2, 5, 10, 30, 65, 100, 135, np.inf)
BINS = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(PT[:-1], PT[1:])]
PAR = ("d0", "z0", "phi", "pt", "eta")
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
REG = {"all": lambda e: np.ones(len(e), bool), "barrel": lambda e: np.abs(e) < 0.9, "transition": lambda e: (np.abs(e) >= 0.9) & (np.abs(e) < 1.6),
       "endcap": lambda e: np.abs(e) >= 1.6}
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def s68(e):
    e = e[np.isfinite(e)]
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2) if len(e) >= 20 else np.nan
