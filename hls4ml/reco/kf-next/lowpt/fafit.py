"""kf-next/lowpt: field-aware holistic fit.  kf-holistic final (pre-kink 0.08 at 8 cm, Gauss-Newton via least_squares) with the trajectory's curvature per
segment scaled by the bending field of the modules at its ends: f = (B_z - tan(lambda) B_r) / B0, B0 = 3.8112 T, averaged over the segment's two end hits (the
first segment starts at the beam line with B_z = B0, B_r = 0).  B_z, B_r per module (lower-sensor detId) = median of the CMSSW field map at the muon simhits on
that module (a property of the field map, not of the muon; FPGA: two constants per module + one multiply per hit).  Optionally (FE rows) the mean energy loss:
curvature x p0 / (p0 - dE accumulated), dE per module = 1.9 MeV x model x/X0 / sin-or-cos factor (Bethe-Bloch of silicon-like material, about 36 MeV per X0).
Rows: base | FA field-aware | FE field-aware + mean energy loss.  -> fa_{A,B}.npz (hol format); 'pu' -> fapu_{A,B}.npz (two halves of the 200-pileup muons).  Run: bash run.sh fafit.py A,B | pu"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import uproot
from scipy.optimize import least_squares

import common as K
import fitlib as FL

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"
G17 = HERE.parents[1] / "l1-vs-offline" / "gun17" / "fits"
T = pickle.load(open(HOL / "modtab.pkl", "rb"))
B0, PRE, SM = 3.8112, 0.08, 8.0
DEDX = 0.036  # GeV per radiation length (Si-like, minimum ionising)
ROWS = ("base", "FA field-aware trajectory", "FE field-aware + mean energy loss")
BTAB = None


def field_table():
    """detId -> (B_z, B_r) median over the muon simhits on that sensor (A and B)"""
    zs, rs, ds = [], [], []
    for n in "AB":
        h = uproot.open(HERE / f"musim_{n}.root")["simhits"].arrays(["detId", "isLower", "ex", "ey", "xx", "xy", "bx", "by", "bz"], library="np")
        m = h["isLower"] == 1
        x, y = 0.5 * (h["ex"] + h["xx"])[m], 0.5 * (h["ey"] + h["xy"])[m]
        r = np.hypot(x, y)
        ds.append(h["detId"][m]), zs.append(h["bz"][m]), rs.append((h["bx"][m] * x + h["by"][m] * y) / r)
    d, bz, br = (np.concatenate(v) for v in (ds, zs, rs))
    o = np.argsort(d, kind="stable")
    d, bz, br = d[o], bz[o], br[o]
    u, st = np.unique(d, return_index=True)
    en = np.r_[st[1:], len(d)]
    return {int(k): (float(np.median(bz[a:b])), float(np.median(br[a:b]))) for k, a, b in zip(u, st, en)}


def traj_f(p, ds, kinks, k0, f):
    """kf-holistic traj_pre with the curvature of segment i (ending at hit i) multiplied by f[i]; the part before the pre-kink uses f[0]"""
    k, phi, d, z, tl = p
    P = np.array([d * np.sin(phi), -d * np.cos(phi), z])
    kk = k * f[0]
    chord = SM * np.sinc(kk * SM / (2 * np.pi))
    P = P + np.array([chord * np.cos(phi + kk * SM / 2), chord * np.sin(phi + kk * SM / 2), tl * SM])
    phi = phi + kk * SM
    lam = np.arctan(tl)
    phi = phi + k0[0] / np.cos(lam)
    tl = np.tan(lam + k0[1])
    out = []
    for i, s in enumerate(ds):
        s = s - SM if i == 0 else s
        kk = k * f[i]
        chord = s * np.sinc(kk * s / (2 * np.pi))
        P = P + np.array([chord * np.cos(phi + kk * s / 2), chord * np.sin(phi + kk * s / 2), tl * s])
        phi += kk * s
        out.append(P)
        if i < len(kinks):
            lam = np.arctan(tl)
            phi += kinks[i, 0] / np.cos(lam)
            tl = np.tan(lam + kinks[i, 1])
    return np.array(out)


def gfit_fa(H, C, R, bs, bz, br, eloss):
    """kf-holistic gfit (pre-kink) with the field-aware trajectory; bz, br per hit; eloss: also the mean energy loss"""
    w, S, A = FL._w(H, C)
    n, q = len(H), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    p_tot = pt * np.sqrt(1 + q[4] ** 2)
    th = K.theta0(R[:-1], H[:-1, 2], p_tot, q[4], 1.0)
    x = PRE * np.sqrt(1 + q[4] ** 2)
    th0 = 0.0136 / p_tot * np.sqrt(x) * (1 + 0.038 * np.log(x))
    nk = 2 * (n - 1)
    bz0, br0 = np.r_[B0, bz], np.r_[0.0, br]
    if eloss:  # x/X0 crossed before each hit: pre material + module material of the earlier hits (path length as fits.theta0)
        path = np.sqrt(1 + q[4] ** 2) * np.where(np.abs(H[:, 2]) < 120.0, 1.0, 1 / max(abs(q[4]), 1e-3))
        xx = np.r_[PRE * np.sqrt(1 + q[4] ** 2), (R * path)[:-1]]
        loss = DEDX * np.cumsum(xx)  # GeV lost before each hit
        efac = p_tot / np.maximum(p_tot - 0.5 * (np.r_[0.0, loss[:-1]] + loss), 0.5 * p_tot)
    else:
        efac = np.ones(n)

    def fseg(tl):
        b = (bz0 - tl * br0) / B0
        return 0.5 * (b[:-1] + b[1:]) * efac

    white = lambda v: np.einsum("nij,nj->ni", A, H - traj_f(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], fseg(v[4]))).ravel()
    pri = lambda v: np.r_[v[5 + n:5 + n + nk] / np.repeat(th, 2), v[5 + n + nk:] / th0]
    x0 = np.r_[q, np.zeros(nk + 2)]
    xs = np.r_[S, np.repeat(th, 2), th0, th0]
    res = (lambda v: np.r_[white(v), pri(v)]) if bs is None else (lambda v: np.r_[white(v), pri(v), v[2] / bs])
    g = least_squares(res, x0, method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
    return FL.params(H, g.x[:5])


def one(job):
    res = np.full((2, len(ROWS), 5), np.nan)
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        S = job["off"][c]["stubs"]
        try:
            H, C, Rr, si, isps = K.assemble(S, T, lorentz=True, bend=True)
            o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
            det = np.array([S[k]["detId"] for k in o])[si]
            bzr = np.array([BTAB.get(int(d), (B0, 0.0)) for d in det])
            bs = FL.BS if c == 0 else None
            res[c, 0] = K.gfit(H, C, Rr, bs, 1.0, PRE, SM)[0]
            res[c, 1] = gfit_fa(H, C, Rr, bs, bzr[:, 0], bzr[:, 1], False)
            res[c, 2] = gfit_fa(H, C, Rr, bs, bzr[:, 0], bzr[:, 1], True)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
            pass
    return res


def main(name):
    global BTAB
    BTAB = field_table()
    print("field table: modules", len(BTAB), "B_z range", round(min(v[0] for v in BTAB.values()), 3), round(max(v[0] for v in BTAB.values()), 3),
          "B_r range", round(min(v[1] for v in BTAB.values()), 3), round(max(v[1] for v in BTAB.values()), 3), flush=True)
    if name == "pu":  # 200-pileup muons (boxfast's loader, loosely genuine official tracks); the field table is from gun17, so no truth of these muons enters
        sys.path.insert(0, str(HERE.parent / "boxfast"))
        import run_bf as RB
        jobs = RB.jobs_for("pu", None)
    else:
        jobs = pickle.load(open(G17 / f"jobs_{name}.pkl", "rb"))
    lim = int(os.environ.get("FA_LIMIT", 0)) or None
    jobs = jobs[:lim]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = np.array(p.map(one, jobs, chunksize=8))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    if name == "pu":  # two halves so evalmat.py (prefix fapu) can read it as _A / _B
        h = len(jobs) // 2
        for part, sl in (("A", slice(0, h)), ("B", slice(h, None))):
            np.savez_compressed(HERE / f"fapu_{part}.npz", res=res[sl], rows=np.array(ROWS), **{k: v[sl] for k, v in meta.items()})
        print("pu", len(jobs), "muons done", flush=True)
        return
    np.savez_compressed(HERE / f"fa_{name}{'_test' if lim else ''}.npz", res=res, rows=np.array(ROWS), **meta)
    if not lim:
        h = np.load(HOL / f"hol_{name}_final.npz")
        r = list(map(str, h["rows"])).index("P2 pre-kink 0.08 at 8cm")
        print(name, "base vs kf-holistic final: max |difference|", np.nanmax(np.abs(res[:, :, 0] - h["res"][:, :, r]).reshape(-1, 5), 0), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
