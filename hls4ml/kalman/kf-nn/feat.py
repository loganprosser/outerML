"""kf-nn: per-track fit products from the official L1 stubs, for the nets.
featurize(off, beam) -> dict of float arrays (None if unfittable). `off` = dict(stubs=[dict(Pin, detId, bendFE, bendOff)], pt, eta, phi, z0, d0, chi2red, nstub) of the official track (gun17 jobs format).
Fits (all parameters in FastFit convention c [1/GeV, signed], eta, phi [rad, global frame], d0 [cm], z0 [cm]):
  ff    FastFit on the RAW stub positions (hits-signal/data.py features(): unweighted algebraic circle fit + z(s) line), local = per-hit offsets (24), cl = 4 inner-hit estimates (fpga-config/classic.py)
  kf    K4c of kf-improve (outside-in Kalman filter, Lorentz-corrected stubs, bend pseudo-hit, scattering process noise, pre-first-stub kink, beam line in beam mode), code of kf-improve/run_rows.py
        (K3a filter pass fixes the pT of the process noise, then the outside-in pass); extra outputs: covariance, chi2 parts, per-stub residuals to the final track
  off   official KF output (pt, eta, phi, z0, d0, chi2red, nstub)
Run through run.sh (PYTHONPATH as kf-improve/run.sh)."""
import importlib.util
import pickle
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import kfimp as M

HERE = Path(__file__).resolve().parent
HLS = HERE.parents[1]
RECO = HLS / "reco"
T = pickle.load(open(RECO / "kf-pileup" / "modtab_pu.pkl", "rb"))  # gun17 module table + 291 modules (kf-pileup/ext_modtab.py)
PRE = (0.08, 8.0)
NSLOT = 6
wrap = K.wrap


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


hs = _load("hs_data", HLS / "hits-signal" / "data.py")  # features(): FastFit + local offsets
from pipeline_full import _estimate_s_pca, _signed_arc_lengths, fit_helix_xyz_pca_linearized  # noqa: E402


def classic4(h, csign):
    """fpga-config/classic.py classic() on the first 6 hits (um relative to FastFit)"""
    h = h[:6]
    A = np.c_[h[:, 0], h[:, 1], np.ones(len(h))]
    a, b, c = np.linalg.lstsq(A, -(h[:, :2] ** 2).sum(1), rcond=None)[0]
    C = np.array([-a / 2, -b / 2])
    R = np.sqrt(C @ C - c)
    out = np.zeros(4)
    P1, P2 = h[0, :2], h[1, :2]
    M_, half = (P1 + P2) / 2, np.linalg.norm(P2 - P1) / 2
    n = np.array([-(P2 - P1)[1], (P2 - P1)[0]]) / (2 * half)
    k = np.sqrt(max(R * R - half * half, 0.0))
    C2 = min((M_ + k * n, M_ - k * n), key=lambda q: np.linalg.norm(q - C))
    out[0] = -csign * (np.linalg.norm(C2) - np.linalg.norm(C))
    try:
        a3, b3, c3 = np.linalg.solve(np.c_[h[:3, 0], h[:3, 1], np.ones(3)], -(h[:3, :2] ** 2).sum(1))
        C3 = np.array([-a3 / 2, -b3 / 2])
        out[1] = csign * ((np.sqrt(C3 @ C3 - c3) - np.linalg.norm(C3)) - (R - np.linalg.norm(C)))
    except (np.linalg.LinAlgError, FloatingPointError):
        pass
    s, unwrapped, flip = _signed_arc_lengths(h[:, 0], h[:, 1], C[0], C[1], R)
    s = s - _estimate_s_pca(C[0], C[1], R, unwrapped, flip)
    line = np.linalg.lstsq(np.c_[np.ones_like(s), s], h[:, 2], rcond=None)[0]
    out[2] = (h[0, 2] - (h[1, 2] - h[0, 2]) / (s[1] - s[0]) * s[0]) - line[0]
    out[3] = (h[0, 2] - line[1] * s[0]) - line[0]
    return 1e4 * np.nan_to_num(out)


def pattern(S):
    """layer pattern: 6 barrel layers + 5 disk wheels hit by the stubs (0/1)"""
    p = np.zeros(11)
    for s in S:
        t = T[s["detId"]]
        sub, lay, _, _, _ = K.decode(s["detId"], t["barrel"])
        if t["barrel"]:
            p[min(max(lay, 1), 6) - 1] = 1
        else:
            p[6 + min(max(lay, 1), 5) - 1] = 1
    return p


def kf_oi(steps, q, beam, q_fix, sig_beam=1e-3):
    """kfimp.run_kf(mode='oi', pn=True, ms=1, pre=PRE, pt_q='fix', q_fix=q_fix) with extra outputs: -> qo, C (5x5), chi2 position, n position, chi2 bend, n bend, residuals [nstep, 2 meas, 2]"""
    n = len(steps)
    ptot_f = lambda qq: 0.3 * 3.8 / (100 * max(abs(qq[0]), 1e-7)) * np.sqrt(1 + qq[4] ** 2)

    def Qk(i):
        G = M.kink_G(q, steps[i]["s"])
        th = M.theta_of(steps[i], q_fix, 1.0)
        return th * th * (G @ G.T)

    def Qpre():
        G = M.kink_G(q, PRE[1])
        xx = PRE[0] * np.sqrt(1 + q_fix[4] ** 2)
        th = 0.0136 / ptot_f(q_fix) * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
        return th * th * (G @ G.T)

    C = M.prior(False, sig_beam)
    x = np.zeros(5)
    chi = np.zeros(2)
    cnt = np.zeros(2, int)
    for i in range(n - 1, -1, -1):
        for k, (m, Hm, R) in enumerate(steps[i]["meas"]):
            S = R + Hm @ C @ Hm.T
            Si = np.linalg.inv(S)
            v = m - Hm @ x
            kk = min(k, 1)
            chi[kk] += v @ Si @ v
            cnt[kk] += 2
            Kg = C @ Hm.T @ Si
            x = x + Kg @ v
            C = 0.5 * ((np.eye(5) - Kg @ Hm) @ C + ((np.eye(5) - Kg @ Hm) @ C).T)
        C = C + (Qk(i - 1) if i > 0 else np.zeros((5, 5)))
    C = C + Qpre()
    if beam:
        hb = np.zeros(5)
        hb[2] = 1.0
        Sg = hb @ C @ hb + sig_beam ** 2
        Kg = C @ hb / Sg
        x = x + Kg * (-(q[2] + x[2]))
        C = C - np.outer(Kg, hb @ C)
    res = np.zeros((n, 2, 2))
    for i in range(n):
        for k, (m, Hm, R) in enumerate(steps[i]["meas"][:2]):
            res[i, k] = m - Hm @ x
    return q + x, C, chi[0], cnt[0], chi[1], cnt[1], res


def featurize(off, beam, check=False):
    S0 = off["stubs"]
    if len(S0) < 3 or any(s["detId"] not in T for s in S0):
        return None
    S = sorted(S0, key=lambda d: np.linalg.norm(d["Pin"]))
    hits = np.array([s["Pin"] for s in S], float)
    n = len(S)
    out = {}
    try:
        # ---- FastFit on raw stub positions
        f = hs.features(hits, list(range(min(n, NSLOT))))
        rot = -np.arctan2(hits[0, 1], hits[0, 0])
        ff = f[:5].copy()
        ff[2] = wrap(ff[2] - rot)  # global frame
        out["ff"], out["ff_local"], out["rot"] = ff, f[35:59], rot
        out["cl"] = classic4(hits, -1.0 if ff[0] < 0 else 1.0)
        # ---- improved KF K4c
        Hr, Cr, Rr, si_r, ps_r = K.assemble(S, T, lorentz=True, bend=True)
        w, _, _ = FL._w(Hr, Cr, FL.BS if beam else None)
        q = w.x[:5]
        steps = M.build_steps(Hr, Cr, Rr, si_r, ps_r, q, scat_unc=0.0)
        qf, _ = M.run_kf(steps, q, beam, mode="filter", pn=True, ms=1.0, pre=None)  # K3a: fixes the pT of the process noise
        qo, Cov, chi_p, n_p, chi_b, n_b, res = kf_oi(steps, q, beam, qf)
        if check:
            qo2, _ = M.run_kf(steps, q, beam, mode="oi", pn=True, ms=1.0, pre=PRE, pt_q="fix", q_fix=qf)
            assert np.allclose(qo, qo2, rtol=1e-9, atol=1e-12), (qo, qo2)
        kf = FL.params(Hr, qo)
        out["kf"] = kf
        out["kf_sig"] = FL.sigma(Hr, qo, Cov)  # predicted 1 sigma (d0 um, z0 um, phi mrad, pt %, eta 1e-4)
        sd = np.sqrt(np.maximum(np.diag(Cov), 1e-300))
        cor = Cov / np.outer(sd, sd)
        out["kf_corr"] = cor[np.triu_indices(5, 1)]
        out["kf_chi"] = np.array([chi_p / max(n_p, 1), chi_b / max(n_b, 1), n, chi_p, chi_b])
        rs = np.zeros((NSLOT, 5))  # per stub in radial order: r [cm], residual of the lower hit (2) and of the bend pseudo-hit (2) in the plane normal to the track [um]; 0 beyond n stubs
        mk = np.zeros(NSLOT)
        for i in range(min(n, NSLOT)):
            rs[i, 0] = np.hypot(*S[i]["Pin"][:2])
            rs[i, 1:3] = 1e4 * res[i, 0]
            rs[i, 3:5] = 1e4 * res[i, 1] if len(steps[i]["meas"]) > 1 else 0.0
            mk[i] = 1
        out["kf_res"] = np.concatenate([rs.ravel(), mk])
        out["pattern"] = pattern(S)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
        return None
    sg = -1.0 if ff[0] < 0 else 1.0  # sign of the curvature from the stub geometry (as FastFit)
    out["off"] = np.array([sg / off["pt"], off["eta"], off["phi"], -off["d0"], off["z0"]])  # official d0 = -d0 of the FastFit convention (kf-holistic report.py: off d0 - d0h, ours d0 + d0h)
    out["off_chi"] = np.array([off["chi2red"], off["nstub"]])
    return out


SHAPES = dict(ff=5, ff_local=24, rot=1, cl=4, kf=5, kf_sig=5, kf_corr=10, kf_chi=5, kf_res=36, pattern=11, off=5, off_chi=2)


def stack(results):
    """list of featurize() dicts (or None) -> dict of arrays [N, ...] (NaN rows where None), plus ok [N]"""
    N = len(results)
    out = {k: np.full((N, d), np.nan) for k, d in SHAPES.items()}
    ok = np.zeros(N, bool)
    for i, r in enumerate(results):
        if r is None:
            continue
        ok[i] = True
        for k in SHAPES:
            out[k][i] = np.atleast_1d(r[k])
    out["ok"] = ok
    return out
