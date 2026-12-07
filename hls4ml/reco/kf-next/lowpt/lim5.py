"""kf-next/lowpt: the Cramer-Rao limit of kf-limit (set L4m: exact covariance, bend, pre-first-stub kink, beam line, measured stub errors) with the scattering
widths calibrated on Geant4 truth (matfit.calib tables, both event parities averaged; module kinks per class x |eta| bin, pre-first-stub kink per |eta| bin).
Sets (estimator widths / true widths):
  L4m   model / model                    (= kf-limit L4m, check)
  L5    calibrated / calibrated          the limit with the real material
  L5s   model / calibrated               the fit as it is (model material) when the material is the real one (sandwich covariance)
  L5mod calibrated modules only (both), L5pre calibrated pre-kink only (both)
-> lim5_{A,B}.npz (sig [N, 2 coll, sets, 5] in lib.sig_ff columns).  Run: bash run.sh lim5.py A,B  (RI_PROCS)"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "kf-limit"))
import lib as L  # noqa: E402  kf-limit
import limit as LM  # noqa: E402
import fits as FT  # noqa: E402
import matfit as MF  # noqa: E402

SETS = ("L4m", "L5", "L5s", "L5mod", "L5pre")
CAL = MF.calib()
TAB = 0.5 * (CAL[0][0] + CAL[1][0])
PRET = 0.5 * (CAL[0][1] + CAL[1][1])


def cov_f(J, C, R, H, q, beam, fe, fe0, ft, ft0):
    """kf-limit lib.cov5 (scat, pre) with estimator kink widths = model x fe (pre x fe0) and true widths = model x ft (pre x ft0); sandwich when they differ"""
    n = len(H)
    A, _ = FT.whiteners(C)
    nv = J.shape[2]
    Jw = -np.einsum("nij,njk->nik", A, J).reshape(3 * n, nv)
    thm, th0m = L.prior_widths(R, H, q, 1)
    th, th0 = thm * fe[:-1], th0m * fe0
    tt, tt0 = thm * ft[:-1], th0m * ft0
    nk = 2 * (n - 1)
    P = np.zeros((nk + 2, nv))
    P[np.arange(nk), 5 + n + np.arange(nk)] = 1 / np.repeat(th, 2)
    P[nk + np.arange(2), 5 + n + nk + np.arange(2)] = 1 / th0
    rows = [Jw, P]
    vy = [np.ones(3 * n), np.r_[(np.repeat(tt, 2) / np.repeat(th, 2)) ** 2, np.full(2, (tt0 / th0) ** 2)]]
    if beam:
        b = np.zeros((1, nv))
        b[0, 2] = 1 / L.BS
        rows.append(b)
        vy.append(np.ones(1))
    Jf = np.vstack(rows)
    S = np.r_[L.SCQ, np.ones(n), np.repeat(th, 2), [th0] * 2]
    JS = Jf * S[None, :]
    Mi = np.linalg.pinv(JS.T @ JS, hermitian=True)
    v = np.concatenate(vy)
    if np.allclose(v, 1):
        cov = S[:, None] * Mi * S[None, :]
    else:
        cov = S[:, None] * (Mi @ (JS.T * v[None, :]) @ JS @ Mi) * S[None, :]
    return cov[:5, :5]


def one(job):
    out = np.full((2, len(SETS), 5), np.nan)
    q = L.true_q(job)
    e = MF.ebin(np.array([job["eta"]]))[0]
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        St = job["off"][c]["stubs"]
        try:
            cfg = L.configs(St, q)
            b = cfg[1]
            H, R, J, det = b["H"], b["R"], b["J"][1], b["det"]
            C = L.hits_of(St, True, "exact", q, LM.over_meas)[1]
            f = np.array([TAB[int(L.T[d]["ps"]), int(L.T[d]["barrel"]), e] if r > 0 else 1.0 for d, r in zip(det, R)])
            one_ = np.ones(len(H))
            fp = PRET[e]
            for i, (fe, fe0, ft, ft0) in enumerate(((one_, 1, one_, 1), (f, fp, f, fp), (one_, 1, f, fp), (f, 1, f, 1), (one_, fp, one_, fp))):
                out[c, i] = L.sig_ff(H, q, cov_f(J, C, R, H, q, c == 0, fe, fe0, ft, ft0))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
            continue
    return out


def main(name):
    jobs = pickle.load(open(L.G17 / f"jobs_{name}.pkl", "rb"))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        sig = np.array(p.map(one, jobs, chunksize=8))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta")}
    np.savez_compressed(HERE / f"lim5_{name}.npz", sig=sig, names=np.array(SETS), **meta)
    old = np.load(HERE.parents[1] / "kf-limit" / f"lim_{name}.npz")
    k = list(map(str, old["names"])).index("L4m")
    d = np.abs(sig[:, :, 0] / old["sig"][:, :, k] - 1)
    print(name, "L4m vs kf-limit: max relative difference per column", np.nanmax(d.reshape(-1, 5), 0), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
