"""kf-next/lowpt: synthetic stubs on the fit's own trajectory model (kf-holistic traj_pre: true perigee, uniform field, no energy loss, one kink after each stub's
lower hit, one kink at 8 cm before the first stub) with the kink angles taken from Geant4 or drawn.
Realised kinks per muon (official prompt/extended track stubs): between the entries of consecutive stubs' lower simhits (direction change minus the field-predicted
turn, bending plane x cos(lambda), dip), and vertex -> first stub (pre-kink).  Synthetic hits: model trajectory at the arc lengths of the truth helix crossings
(kf-limit lib.arcs), moved along the track onto each module plane; across coordinate exact, along coordinate = the real stub's.
Rows (fit = kf-holistic final, beam coll 0 / free coll 1; truth = the perigee of the synthetic trajectory = TP truth):
  S-real        Geant4 kinks
  S-clip3       Geant4 kinks clipped at +-3 calibrated core widths (matfit tables x model width)
  S-gauss-core  Gaussian kinks, sigma = calibrated core width (truth.py s68 tables)
  S-gauss-rms   Gaussian kinks, sigma = the 99.5 %-trimmed rms of the Geant4 kinks of the class x |eta| bin
  S-gauss-model Gaussian kinks, sigma = the fit's model width (the limit's assumption)
  S-real-nopre  Geant4 module kinks, no pre-kink
-> syn_{A,B}.npz.  Run: bash run.sh synth.py A,B"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "kf-limit"))
import lib as L  # noqa: E402
import common as K  # noqa: E402
import fitlib as FL  # noqa: E402
import matfit as MF  # noqa: E402
import truth as TR  # noqa: E402

ROWS = ("S-real", "S-clip3", "S-gauss-core", "S-gauss-rms", "S-gauss-model", "S-real-nopre")
CAL = MF.calib()
TAB = 0.5 * (CAL[0][0] + CAL[1][0])
PRET = 0.5 * (CAL[0][1] + CAL[1][1])
SIM = None
RMS = None


def rms_tables():
    """99.5 %-trimmed rms of (Geant4 kink / model width), module kinks per class x |eta| bin and pre-kink per |eta| bin"""
    M = {k: np.concatenate([np.load(HERE / f"truth_{n}.npz")[k] for n in "AB"]) for k in
         ("mod_sub", "mod_ps", "mod_tl", "mod_kb", "mod_kd", "mod_th", "pre_tl", "pre_kb", "pre_kd", "pre_th")}

    def trms(u):
        u = u[np.isfinite(u)]
        if len(u) < 50:
            return np.nan
        c = np.quantile(np.abs(u), 0.995)
        return float(np.sqrt(np.mean(u[np.abs(u) <= c] ** 2)))
    tab = np.ones((2, 2, MF.NE))
    eb = MF.ebin(np.arcsinh(M["mod_tl"]))
    for ps in (0, 1):
        for br in (0, 1):
            c = (M["mod_ps"] == ps) & ((M["mod_sub"] == 5) == br)
            u = np.r_[M["mod_kb"][c] / M["mod_th"][c], M["mod_kd"][c] / M["mod_th"][c]]
            allc = trms(u)
            for e in range(MF.NE):
                cc = c & (eb == e)
                v = trms(np.r_[M["mod_kb"][cc] / M["mod_th"][cc], M["mod_kd"][cc] / M["mod_th"][cc]])
                tab[ps, br, e] = v if np.isfinite(v) else allc
    eb = MF.ebin(np.arcsinh(M["pre_tl"]))
    pre = np.array([trms(np.r_[M["pre_kb"][eb == e] / M["pre_th"][eb == e], M["pre_kd"][eb == e] / M["pre_th"][eb == e]]) for e in range(MF.NE)])
    return tab, pre


def load_sim(name):
    h = uproot.open(HERE / f"musim_{name}.root")["simhits"].arrays(library="np")
    m = (np.abs(h["pdg"]) == 13) & (h["process"] == 0) & (h["isLower"] == 1)
    h = {k: v[m] for k, v in h.items()}
    key = h["evt"] * 1000 + h["tpIdx"]
    o = np.lexsort((h["tof"], key))
    h = {k: v[o] for k, v in h.items()}
    key = key[o]
    h["mid"] = np.stack([(h["ex"] + h["xx"]) / 2, (h["ey"] + h["xy"]) / 2, (h["ez"] + h["xz"]) / 2], 1)
    ks, st = np.unique(key, return_index=True)
    en = np.r_[st[1:], len(key)]
    t = uproot.open(HERE / f"musim_{name}.root")["simtracks"].arrays(library="np")
    tk = dict(zip((t["evt"] * 1000 + t["tpIdx"]).tolist(), range(len(t["evt"]))))
    return dict(h=h, t=t, tk=tk, span=dict(zip(ks.tolist(), zip(st.tolist(), en.tolist()))))


def kinks_of(job, S, o):
    """realised (kb, kd) after each stub (in |Pin| order) but the last, and the pre-kink; None if a stub has no matched lower simhit"""
    sp = SIM["span"].get(job["evt"] * 1000 + job["tp"])
    ti = SIM["tk"].get(job["evt"] * 1000 + job["tp"])
    if sp is None or ti is None:
        return None
    h, t = SIM["h"], SIM["t"]
    idx = []
    for k in o:
        P = S[k]["Pin"] + L.T[S[k]["detId"]]["shift"]
        d = np.linalg.norm(h["mid"][sp[0]:sp[1]] - P, axis=1)
        d[h["detId"][sp[0]:sp[1]] != S[k]["detId"]] = np.inf  # the muon's simhit on the stub's own lower sensor
        i = int(np.argmin(d))
        if not np.isfinite(d[i]):
            return None
        idx.append(sp[0] + i)
    pair = {k: np.r_[t[k][ti], h[k][idx]] for k in ("px", "py", "pz")}
    pair.update(ex=np.r_[t["vx"][ti], h["ex"][idx]], ey=np.r_[t["vy"][ti], h["ey"][idx]], bx=np.r_[0.0, h["bx"][idx]], by=np.r_[0.0, h["by"][idx]],
                bz=np.r_[TR.B0, h["bz"][idx]], pdg=np.full(len(idx) + 1, t["pdg"][ti]), key=np.zeros(len(idx) + 1))
    i, j, kb, kd, _, _ = TR.segments(pair)
    return np.stack([kb, kd], 1)  # row 0 = pre-kink, rows 1.. = after stub k


def synth_hits(q, Hr, det, ds, kinks, k0):
    """model trajectory at the arc lengths, moved along the local direction onto each module plane; along coordinate from the real hit"""
    P = K.traj_pre(q, ds, kinks, k0, MF.SM)
    eps = 1e-3
    out = []
    for i in range(len(Hr)):
        dd = ds.copy()
        dd[i] += eps
        Pe = K.traj_pre(q, dd[:i + 1], kinks[:i], k0, MF.SM)[-1] if i > 0 else K.traj_pre(q, dd[:1], kinks[:0], k0, MF.SM)[-1]
        u = (Pe - P[i]) / np.linalg.norm(Pe - P[i])
        t = L.T[det[i]]
        n = t["n"]
        a = ((Hr[i] - P[i]) @ n) / (u @ n)
        X = P[i] + a * u
        v = t["v"]
        out.append(X + ((Hr[i] - X) @ v) * v)
    return np.array(out)


def one(job):
    res = np.full((2, len(ROWS), 5), np.nan)
    rng = np.random.default_rng([job["evt"], job["tp"], 23])
    q = L.true_q(job)
    e = MF.ebin(np.array([job["eta"]]))[0]
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        S = job["off"][c]["stubs"]
        try:
            o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
            H, C, R, si, isp, det = L.hits_of(S, True, "exact")
            kr = kinks_of(job, S, o)
            if kr is None:
                continue
            s = L.arcs(q, H, det)
            if np.isnan(s).any():
                continue
            ds = np.diff(np.r_[0.0, s])
            n = len(H)
            # kink after hit i: the stub's realised kink after its lower hit (if it is not the last stub), 0 after pseudo-hits
            kin = np.zeros((n - 1, 2))
            core = np.zeros(n - 1)
            rms = np.zeros(n - 1)
            th_m, th0_m = L.prior_widths(R, H, q, 1)
            for i in range(n - 1):
                if isp[i] or si[i] == si.max():
                    continue
                kin[i] = kr[1 + si[i]]
                t = L.T[det[i]]
                core[i] = TAB[int(t["ps"]), int(t["barrel"]), e] * th_m[i]
                rms[i] = RMS[0][int(t["ps"]), int(t["barrel"]), e] * th_m[i]
            k0 = kr[0]
            c0, r0 = PRET[e] * th0_m, RMS[1][e] * th0_m
            mk = core > 0
            draws = {
                "S-real": (kin, k0),
                "S-clip3": (np.clip(kin, -3 * core[:, None], 3 * core[:, None]), np.clip(k0, -3 * c0, 3 * c0)),
                "S-gauss-core": (rng.normal(0, 1, kin.shape) * core[:, None], rng.normal(0, c0, 2)),
                "S-gauss-rms": (rng.normal(0, 1, kin.shape) * rms[:, None], rng.normal(0, r0, 2)),
                "S-gauss-model": (rng.normal(0, 1, kin.shape) * np.where(mk, th_m, 0)[:, None], rng.normal(0, th0_m, 2)),
                "S-real-nopre": (kin, np.zeros(2)),
            }
            for r, nm in enumerate(ROWS):
                kk, kk0 = draws[nm]
                Hs = synth_hits(q, H, det, ds, kk, kk0)
                res[c, r] = K.gfit(Hs, C, R, FL.BS if c == 0 else None, 1.0, 0.08, 8.0)[0]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
            continue
    return res


def main(name):
    global SIM, RMS
    RMS = rms_tables()
    print("trimmed rms / model, PS barrel", RMS[0][1, 1].round(2), "\n 2S barrel", RMS[0][0, 1].round(2), "\n PS disk", RMS[0][1, 0].round(2), "\n 2S disk",
          RMS[0][0, 0].round(2), "\n pre", RMS[1].round(2), flush=True)
    SIM = load_sim(name)
    jobs = pickle.load(open(L.G17 / f"jobs_{name}.pkl", "rb"))
    lim = int(os.environ.get("SYN_LIMIT", 0)) or None
    jobs = jobs[:lim]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = np.array(p.map(one, jobs, chunksize=8))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(HERE / f"syn_{name}{'_test' if lim else ''}.npz", res=res, rows=np.array(ROWS), **meta)
    print(name, "done, finite rows (beam):", np.isfinite(res[:, 0, :, 0]).mean(0).round(3), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
