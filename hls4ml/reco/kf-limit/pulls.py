"""Task 5 inputs: predicted sigma of (a) the official default KF (python port of kf-improve, final state covariance C of KFParamsComb, returned here) and
(b) our final fit (kf-holistic row 'P2 pre-kink 0.08 at 8cm'): its own Gauss-Newton error matrix = (J^T J)^-1 of the same model (lib.cov5, set L4 assumed errors, Highland priors with the
fitted pT) evaluated at the FITTED parameters (FastFit -> perigee).  -> pull_{A,B}.npz : sig_off [N,2,5], port [N,2,7], sig_our [N,2,5]  (d0 um, z0 um, phi mrad, sigma_c/|c|, eta 1e-4)
usage: pulls.py A,B [limit]"""
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

import lib as L
import common as K
import fitlib as FL
import kfimp as M

T = L.T
HOL = L.RECO / "kf-holistic"
IMP = L.RECO / "kf-improve"
FINAL = "P2 pre-kink 0.08 at 8cm"
wrap = M.wrap


def official_kf_cov(G, seed, npar, scat=0.00075, ho=True, alpha_on=True):
    """kfimp.official_kf verbatim, returning also the final state covariance C (state: inv2R, phi0, z0, tanL[, d0])"""
    qpt, phi_s, z0s, tl0, d0s = seed
    n = npar
    x = np.array([M.IPR * qpt / 2, 0.0, z0s, tl0] + ([d0s] if n == 5 else []))
    C = np.zeros((n, n))
    C[0, 0], C[1, 1], C[2, 2], C[3, 3] = (0.0314 * M.IPR / 2) ** 2, 0.0102 ** 2, 5.0 ** 2, 0.5 ** 2
    if n == 5:
        C[4, 4] = 1.0
    cand_inv2R = M.IPR * qpt / 2
    cand_pt = abs(1.0 / qpt)
    sig2 = (scat / cand_pt) ** 2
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
            if (not g["barrel"]) and (not g["ps"]):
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
        R = V + H @ C @ H.T
        Ri = np.linalg.inv(R) if np.linalg.det(R) > 0 else 9.9e9 * np.eye(2)
        Kg = C @ H.T @ Ri
        x = x + Kg @ d
        C = (np.eye(n) - Kg @ H) @ C
    out = np.array([2 * x[0] / M.IPR, phi_s + x[1], x[2], x[3], x[4] if n == 5 else 0.0, 0.0, 0.0])
    return out, C, x


def cov_to_sig(x, C, npar):
    """state covariance -> (d0 um, z0 um, phi mrad, sigma_c/|c|, eta 1e-4)"""
    sd = np.sqrt(np.maximum(np.diag(C), 0))
    return np.array([1e4 * sd[4] if npar == 5 else np.nan, 1e4 * sd[2], 1e3 * sd[1], sd[0] / abs(x[0]), 1e4 * sd[3] / np.sqrt(1 + x[3] ** 2)])


def q_from_ff(p, qtrue):
    """FastFit (c, eta, phi, d0, z0) -> perigee (kappa, phi0, d, z0, tanl); charge sign from the truth"""
    c, eta, phi, d0, z0 = p
    return np.array([np.sign(qtrue[0]) * 0.3 * 3.8 / 100 * abs(c), phi, -d0, z0, np.sinh(eta)])


def one(args):
    job, ours, qref = args
    sig_off = np.full((2, 5), np.nan)
    port = np.full((2, 7), np.nan)
    sig_our = np.full((2, 5), np.nan)
    qt = L.true_q(job)
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        St = job["off"][c]["stubs"]
        npar = 4 if c == 0 else 5
        try:
            q = qref[c]
            if np.isfinite(q).all():
                G = M.stub_geo(St, T)
                sd = (-q[0] / M.IPR, q[1], q[3], q[4], q[2])
                o, C, x = official_kf_cov(G, sd, npar)
                port[c] = o
                sig_off[c] = cov_to_sig(x, C, npar)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
            pass
        try:
            if np.isfinite(ours[c]).all():
                qe = q_from_ff(ours[c], qt)
                H, C, R, si, isp, det = L.hits_of(St, True)
                s = L.arcs(qe, H, det)
                if np.isnan(s).any():
                    continue
                J = L.jac_traj(qe, np.diff(np.r_[0.0, s]), 1)
                cov = L.cov5(J, C, R, H, qe, 1, 1, c == 0)
                sig_our[c] = L.sig_ff(H, qe, cov)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
            pass
    return sig_off, port, sig_our


def main(name, limit=None):
    jobs = pickle.load(open(L.G17 / f"jobs_{name}.pkl", "rb"))[:limit]
    h = np.load(HOL / f"hol_{name}_final.npz")
    im = np.load(IMP / f"imp_{name}_main.npz")
    assert np.array_equal(h["evt"][:len(jobs)], [j["evt"] for j in jobs]) and np.array_equal(im["tp"][:len(jobs)], [j["tp"] for j in jobs])
    ri = list(h["rows"]).index(FINAL)
    ours = h["res"][:len(jobs), :, ri]
    qref = im["qref"][:len(jobs)]
    with Pool(min(int(os.environ.get("RI_PROCS", 24)), 24)) as p:
        res = p.map(one, list(zip(jobs, ours, qref)), chunksize=16)
    np.savez_compressed(L.HERE / f"pull_{name}{'_test' if limit else ''}.npz", sig_off=np.array([r[0] for r in res]), port=np.array([r[1] for r in res]), sig_our=np.array([r[2] for r in res]))
    print(name, "done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    lim = int(a[-1]) if len(a) > 1 else None
    for n in a[0].split(","):
        main(n, lim)
