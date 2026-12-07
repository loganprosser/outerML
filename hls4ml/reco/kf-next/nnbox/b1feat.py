"""nnbox: B1 (boxcheap primary: K4 RTS smoother, EP truncated-Gaussian site per real hit with the table cavity, one outside-in pass) with the extra outputs of kf-nn feat.py
(covariance, chi2 of position and bend, per-stub residuals to the final track) + the EP-corrected along residual per stub.
B1 is run exactly as boxcheap run_bk.py 'fin' row "B1 ..." (module table kf-holistic modtab.pkl, K.assemble lorentz+bend, FastFit-type seed FL._w, cavity table cavtab_{c}.json, moment LUT beta edge 0.0625).
  run_b1.py-style use:  bash run.sh b1feat.py gun17 OUT.npz colls=0,1  |  b1feat.py prep OUT.npz F1.npz,F2.npz colls=.. genuine=..   (run_feat.py CLI and job order: rows align with kf-nn's f_*.npz)
  bash run.sh b1feat.py check N      B1 params here == boxcheap bckf.run_rts(rts+oi) on the first N gun17 muons (both modes), and B0 port == kf-nn K4c features."""
import json
import sys

import numpy as np

import common as K
import fitlib as FL
import kfimp as M
import bckf as BK
import bflib as BF
import run_bk as RK
import run_bf as RB
import run_feat as RF

NSLOT = 6
for _c in (0, 1):
    RK.TABC[_c] = json.load(open(RB.Path(RB.__file__).resolve().parent / f"cavtab_{_c}.json"))


def sites_b1(steps, xs, ctab, T):
    """run_bk / bckf.run_rts 'rts+oi' sites (copied): -> {module: (lam', s')}"""
    sites = {}
    ri = {i: k for k, i in enumerate(sorted(i for i, st in enumerate(steps) if st["ext"][0] is not None))}
    for i, st in enumerate(steps):
        if st["ext"][0] is None:
            continue
        m, Hm, R = st["meas"][0]
        info = st["ext"][0]
        z = float(info["b"] @ (m - Hm @ xs[i + 1])) / info["sv"]
        c = float(ctab[ri[i]])
        zc = z * (1.0 + c)
        mt, vt = BF.lut_moments(np.array([zc]), np.array([c]), BK.R3, T)
        mt, vt = float(mt[0]), float(vt[0])
        ln = max(1.0 / vt - 1.0 / c, 0.0)
        sites[i] = (ln, (mt / vt - zc / c) / ln if ln > 1e-9 else 0.0)
    return sites


def kf_oi_b1(steps, q, beam, qfix, sites, sig_beam=1e-3, ms=1.0):
    """bckf.kf(oi=True, pre=PRE, qfix, hook = EP site on the lower hit) with feat.kf_oi's extra outputs
    -> q + x, C (5x5), chi2 pos, n pos, chi2 bend, n bend, residuals [n, 2 meas, 2] to the final track (original measurements), EP-corrected along residual [n] (b (m' - Hm x), cm; nan = no site)"""
    n = len(steps)
    ptot_f = lambda qq: 0.3 * 3.8 / (100 * max(abs(qq[0]), 1e-7)) * np.sqrt(1 + qq[4] ** 2)

    def Qk(i):
        G = M.kink_G(q, steps[i]["s"])
        th = M.theta_of(steps[i], qfix, ms)
        return th * th * (G @ G.T)

    def Qpre():
        G = M.kink_G(q, BK.PRE[1])
        xx = BK.PRE[0] * np.sqrt(1 + qfix[4] ** 2)
        th = np.sqrt(ms) * 0.0136 / ptot_f(qfix) * np.sqrt(xx) * (1 + 0.038 * np.log(xx))
        return th * th * (G @ G.T)

    C = M.prior(False, sig_beam)
    x = np.zeros(5)
    chi, cnt = np.zeros(2), np.zeros(2, int)
    mod = {}
    for i in range(n - 1, -1, -1):
        for k, (m, Hm, R) in enumerate(steps[i]["meas"]):
            if steps[i]["ext"][k] is not None:
                m, R = BK.apply_site(m, R, steps[i]["ext"][k], *sites[i])
                mod[i] = m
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
    ep = np.full(n, np.nan)
    for i in range(n):
        for k, (m, Hm, R) in enumerate(steps[i]["meas"][:2]):
            res[i, k] = m - Hm @ x
        if i in mod:
            m, Hm, _ = steps[i]["meas"][0]
            ep[i] = steps[i]["ext"][0]["b"] @ (mod[i] - Hm @ x)
    return q + x, C, chi[0], cnt[0], chi[1], cnt[1], res, ep


def b1_core(St, beam):
    """-> Hh, steps, q (seed), q1 (K4 RTS), sites, ctab; raises on failure as run_bk.one"""
    if len(St) < 3 or any(s["detId"] not in RB.T for s in St):
        raise KeyError("module")
    Hh, Ch, Rh, si, isps = K.assemble(St, RB.T, lorentz=True, bend=True)
    w, _, _ = FL._w(Hh, Ch, FL.BS if beam else None)
    q = w.x[:5]
    ct = RK.ctab_of(St, Hh, Ch, Rh, si, 0 if beam else 1)
    steps = BK.build_steps2(Hh, Ch, Rh, si, isps, q)
    q1, xs = BK.kf_rts(steps, q, beam)
    sites = sites_b1(steps, xs, ct, BK.lut_for(0.0625))
    return Hh, Ch, Rh, si, isps, steps, q, q1, sites, ct


def featurize(off, beam):
    """same keys/units as kf-nn feat.featurize for the KF part, from B1's final track; + 'ep' (EP-corrected along residual per stub slot, um; 0 where no site / no stub)"""
    St = off["stubs"]
    try:
        Hh, Ch, Rh, si, isps, steps, q, q1, sites, _ = b1_core(St, beam)
        qo, Cov, chi_p, n_p, chi_b, n_b, res, ep = kf_oi_b1(steps, q, beam, q1, sites)
        S = sorted(St, key=lambda d: np.linalg.norm(d["Pin"]))
        n = len(S)
        out = dict(kf=FL.params(Hh, qo), kf_sig=FL.sigma(Hh, qo, Cov))
        sd = np.sqrt(np.maximum(np.diag(Cov), 1e-300))
        out["kf_corr"] = (Cov / np.outer(sd, sd))[np.triu_indices(5, 1)]
        out["kf_chi"] = np.array([chi_p / max(n_p, 1), chi_b / max(n_b, 1), n, chi_p, chi_b])
        rs, mk, e = np.zeros((NSLOT, 5)), np.zeros(NSLOT), np.zeros(NSLOT)
        for i in range(min(n, NSLOT)):
            rs[i, 0] = np.hypot(*S[i]["Pin"][:2])
            rs[i, 1:3] = 1e4 * res[i, 0]
            rs[i, 3:5] = 1e4 * res[i, 1] if len(steps[i]["meas"]) > 1 else 0.0
            mk[i] = 1
            e[i] = 1e4 * ep[i] if np.isfinite(ep[i]) else 0.0
        out["kf_res"] = np.concatenate([rs.ravel(), mk])
        out["ep"] = e
        if not all(np.isfinite(v).all() for v in out.values()):
            return None
        return out
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
        return None


SHAPES = dict(kf=5, kf_sig=5, kf_corr=10, kf_chi=5, kf_res=36, ep=6)


def stack(results):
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


def check(N):
    """B1 params == bckf.run_rts([rts+oi, lutb 0.0625]) (boxcheap's B1) on the first N gun17 muons per mode; prints max |diff|"""
    jobs = RF.jobs_gun17()[:N]
    dmax, nb = 0.0, 0
    for j in jobs:
        for c in (0, 1):
            if c not in j["off"]:
                continue
            St = j["off"][c]["stubs"]
            try:
                Hh, Ch, Rh, si, isps, steps, q, q1, sites, ct = b1_core(St, c == 0)
                ref = BK.run_rts(Hh, Ch, Rh, si, isps, q, c == 0, [dict(mode="rts+oi", lutb=0.0625)], ct)[0]
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
                continue
            mine = FL.params(Hh, kf_oi_b1(steps, q, c == 0, q1, sites)[0])
            d = np.abs(mine - ref)
            d[2] = abs(K.wrap(mine[2] - ref[2]))
            dmax = max(dmax, float(d.max()))
            nb += 1
    print(f"check: {nb} fits, max |B1 here - bckf.run_rts B1| = {dmax:.3g}", flush=True)
    assert dmax < 1e-9


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(int(sys.argv[2]))
    else:
        RF.F = sys.modules[__name__]  # run_feat's runner (same jobs, same order) with this featurize / stack
        RF.main()
