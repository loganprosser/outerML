"""kf-next/lowpt: refit every muon with its stubs moved onto the Geant4 trajectory (real scattering, energy loss and field kept; measurement noise removed).
For every stub of the official track: the muon's simhit on the stub's lower sensor (same detId) and the nearest upper-sensor simhit (< 1 cm); truth point = (entry + exit) / 2.
Only the across-strip coordinate (module axis x) is replaced; the along-strip coordinate stays the real stub's (box quantised), the fit's weights are unchanged.
Rows (kf-holistic final fit, pre-kink 0.08 at 8 cm; beam mode coll 0, free coll 1):
  real          the stubs as measured (= kf-holistic final)
  ideal         lower hit and bend pseudo-hit across coordinate = truth
  ideal lower   lower hit only = truth (bend pseudo-hit as measured)
  ideal + noise truth + Gaussian noise of the measured stub error (meas.json 1 sigma per class and pT bin): closure test, should match 'real'
Stubs without a matched simhit keep their measured position.  -> rep_{A,B}.npz (hol format).  Run: bash run.sh replay.py A,B"""
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import uproot

import common as K
import fitlib as FL

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"
G17 = HERE.parents[1] / "l1-vs-offline" / "gun17" / "fits"
T = pickle.load(open(HOL / "modtab.pkl", "rb"))
ROWS = ("real", "ideal", "ideal lower", "ideal + noise")
MEAS = json.load(open(HERE / "meas.json"))
MPT = (2, 5, 10, 30, 100, np.inf)
SIM = None


def load_sim(name):
    h = uproot.open(HERE / f"musim_{name}.root")["simhits"].arrays(library="np")
    m = (np.abs(h["pdg"]) == 13) & (h["process"] == 0) & (h["isLower"] >= 0)
    h = {k: v[m] for k, v in h.items()}
    key = h["evt"] * 1000 + h["tpIdx"]
    o = np.lexsort((h["tof"], key))
    key = key[o]
    mid = np.stack([(h["ex"] + h["xx"]) / 2, (h["ey"] + h["xy"]) / 2, (h["ez"] + h["xz"]) / 2], 1)[o]
    low = h["isLower"][o]
    det = h["detId"][o]
    ks, st = np.unique(key, return_index=True)
    en = np.r_[st[1:], len(key)]
    return dict(mid=mid, low=low, det=det, span=dict(zip(ks.tolist(), zip(st.tolist(), en.tolist()))))


def meas_sigma(t, pt, which):
    nm = f"{'PS' if t['ps'] else '2S'} {'barrel' if t['barrel'] else 'disk'}"
    b = int(np.clip(np.searchsorted(MPT, pt, "right") - 1, 0, len(MPT) - 2))
    lo, hi = MPT[b], MPT[b + 1]
    r = MEAS.get(f"{nm}|{lo}-{hi}") or MEAS.get(f"{nm}|{float(lo)}-{float(hi)}")
    return 1e-4 * r[which]


def hits(S, j, rng):
    """-> H_real, C, R, and H for each row"""
    sp = SIM["span"].get(j["evt"] * 1000 + j["tp"])
    o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
    out = {r: [] for r in ROWS}
    C, R = [], []
    for k in o:
        s = S[k]
        t = T[s["detId"]]
        hs = K.stub_hits(s, T, lorentz=True, bend=True)
        ml = mu = None
        if sp is not None:
            M, low, det = SIM["mid"][sp[0]:sp[1]], SIM["low"][sp[0]:sp[1]], SIM["det"][sp[0]:sp[1]]
            d = np.linalg.norm(M - hs[0][0], axis=1)
            d[(low != 1) | (det != s["detId"])] = np.inf  # the muon's simhit on the stub's own lower sensor
            il = int(np.argmin(d))
            if np.isfinite(d[il]):
                ml = M[il]
                du = np.linalg.norm(M - ml, axis=1)
                du[low != 0] = np.inf
                iu = int(np.argmin(du))
                mu = M[iu] if du[iu] < 1.0 else None
        for m, (p, c, r) in enumerate(hs):
            C.append(c), R.append(r)
            x = t["x"]
            tr = ml if m == 0 else mu
            ideal = p + ((tr - p) @ x) * x if tr is not None else p
            out["real"].append(p)
            out["ideal"].append(ideal)
            out["ideal lower"].append(ideal if m == 0 else p)
            sg = meas_sigma(t, j["pt"], "lower" if m == 0 else "bend")
            out["ideal + noise"].append(ideal + (rng.normal(0, sg) * x if tr is not None else 0.0))
    return {r: np.array(v) for r, v in out.items()}, np.array(C), np.array(R)


def one(job):
    res = np.full((2, len(ROWS), 5), np.nan)
    rng = np.random.default_rng([job["evt"], job["tp"], 11])
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        try:
            Hs, C, R = hits(job["off"][c]["stubs"], job, rng)
            for i, r in enumerate(ROWS):
                res[c, i] = K.gfit(Hs[r], C, R, FL.BS if c == 0 else None, 1.0, 0.08, 8.0)[0]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
            pass
    return res


def main(name):
    global SIM
    SIM = load_sim(name)
    jobs = pickle.load(open(G17 / f"jobs_{name}.pkl", "rb"))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = np.array(p.map(one, jobs, chunksize=8))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(HERE / f"rep_{name}.npz", res=res, rows=np.array(ROWS), **meta)
    h = np.load(HOL / f"hol_{name}_final.npz")
    r = list(map(str, h["rows"])).index("P2 pre-kink 0.08 at 8cm")
    print(name, "real vs kf-holistic final: max |difference|", np.nanmax(np.abs(res[:, :, 0] - h["res"][:, :, r]).reshape(-1, 5), 0), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
