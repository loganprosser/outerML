"""kf-reco: per-track filter errors (out/*.npz, run_kf.py) -> kf_reco.json.
Cells exactly as evaluate_seeds.py: 5 parameters x 4 |eta| regions x 5 pT groups = 100 (z0 on test_prompt, the others on test_disp), 1 sigma = (P84.13 - P15.87)/2,
W/T/L = better / tie / worse from the paired bootstrap of the 1 sigma difference (95 % interval, B = 2000 resamples, evaluate_seeds.wtl / evaluate.boot).
Rows (each with and without the LUT of out/lut.json, fitted on train_disp only):  O5 O5s O4 O4s I1 I2 (rows.py).
References on the same tracks: the plain gigafit (fit 2, runs/0_*_16x16_lr0.003_s1), NN2 16x16 (runs/2_*_16x16_lr0.003_s1..5: each seed, and the mean prediction of the 5),
deck Step 5 (learn_vars._deck_errors: 10 single nets, and evaluate.deck_step5: mean prediction of the 10), as evaluate_seeds.py handles them."""
import json
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np

import evaluate as EV
import evaluate_seeds as ES
import gf
import kfr
from rows import ROWS

HERE = os.path.dirname(os.path.abspath(__file__))
GF = os.path.dirname(HERE)
PAR = EV.PAR
_G = {}


def run_err(cfg, t, s):
    return np.load(f"{GF}/runs/{cfg}_{t}_16x16_lr0.003_s{s}.npz")["test_e"].astype(np.float64)


def kf_rows():
    out = json.load(open(f"{HERE}/out/lut.json"))["lut"]
    P = {n: np.load(f"{HERE}/out/{n}.npz") for n in ("test_prompt", "test_disp")}
    E, nonfin = {}, {}
    for r in list(ROWS) + ["P"]:
        for lut in ((False, True) if r != "P" else (True,)):
            E[r + ("+LUT" if lut else "")] = {}
            for t in PAR:
                d = P[EV.SET[t]]
                e = d[r + "_err"][:, PAR.index(t)].astype(np.float64)
                if lut:
                    L = out[r][t]
                    e = kfr.lut_apply(e, d[r + "_c"], d[r + "_eta"], np.array(L["edges"]), {int(k): v for k, v in L["med"].items()}, t)
                E[r + ("+LUT" if lut else "")][t] = e
    return E, P


def task(a):
    kind, row, ref = a
    D = _G["D"]
    E = _G["E"][row]
    if kind == "tab":
        return a, dict(s68=ES.tables(E, D, EV.s68), h95=ES.tables(E, D, ES.h95))
    rng = np.random.default_rng(zlib.crc32(f"{row}|{ref}".encode()))
    return a, ES.wtl(E, _G["REF"][ref], D, rng, list(PAR))


def main():
    t0 = time.time()
    EV.NB = 2000
    D = {n: dict(np.load(f"{GF}/data/{n}.npz", allow_pickle=False)) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    E, P = kf_rows()
    REF = {"plain": {t: run_err("0", t, 1) for t in PAR}}
    for s in range(1, 6):
        REF[f"nn2_s{s}"] = {t: run_err("2", t, s) for t in PAR}
    REF["nn2_ens"] = {t: np.mean([REF[f"nn2_s{s}"][t] for s in range(1, 6)], 0) for t in PAR}
    import learn_vars as LV
    single = LV._deck_errors()
    for i, d in enumerate(single):
        REF[f"deck_s{i + 1}"] = d
    REF["deck_ens"] = EV.deck_step5()[0]
    n_deck = len(single)
    print("references loaded", f"{time.time() - t0:.0f} s", flush=True)
    # parity: the plain gigafit's saved errors against gf.plain on the test tracks (same sets)
    _G.update(D=D, E={**E, **{"ref|" + k: v for k, v in REF.items()}}, REF=REF)
    tabs = [("tab", r, None) for r in _G["E"]]
    wtl = [("wtl", r, ref) for r in E for ref in REF]
    with Pool(int(os.environ.get("RK_PROCS", 40))) as p:
        R = dict(p.imap_unordered(task, tabs + wtl, chunksize=1))
    print("bootstrap done", f"{time.time() - t0:.0f} s", flush=True)
    res = dict(n_tracks={n: int(len(d["pt"])) for n, d in D.items()}, units=dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4"), bins=EV.BINS, regions=list(EV.REG),
               B=EV.NB, rows={}, refs={})
    for k in REF:
        res["refs"][k] = R[("tab", "ref|" + k, None)]
    for r in E:
        o = dict(R[("tab", r, None)], nonfinite={t: int((~np.isfinite(E[r][t])).sum()) for t in PAR}, wtl={})
        for ref in REF:
            o["wtl"][ref] = R[("wtl", r, ref)]
        for name, keys in (("nn2_seeds", [f"nn2_s{s}" for s in range(1, 6)]), ("deck_seeds", [f"deck_s{i + 1}" for i in range(n_deck)])):
            w = np.array([[o["wtl"][k]["all"][x] for x in "WTL"] for k in keys])
            o["wtl"][name + "_mean"] = dict(W=float(w[:, 0].mean()), T=float(w[:, 1].mean()), L=float(w[:, 2].mean()), W_min=int(w[:, 0].min()), W_max=int(w[:, 0].max()), n_seeds=len(keys))
            for t in PAR:
                w = np.array([[o["wtl"][k]["per"][t][x] for x in "WTL"] for k in keys])
                o["wtl"][name + "_mean"][t] = [float(v) for v in w.mean(0)]
        res["rows"][r] = o
    # calibration: observed 1 sigma over the median predicted sigma, all tracks
    cal = {}
    for r in ROWS:
        d = {n: np.load(f"{HERE}/out/{n}.npz") for n in ("test_prompt", "test_disp")}
        cal[r] = {t: float(EV.s68(d[EV.SET[t]][r + "_err"][:, i].astype(np.float64)) / np.nanmedian(d[EV.SET[t]][r + "_sig"][:, i])) for i, t in enumerate(PAR)}
    res["observed_over_median_predicted_sigma"] = cal
    json.dump(res, open(f"{HERE}/kf_reco.json", "w"), default=float)
    print("wrote kf_reco.json", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
