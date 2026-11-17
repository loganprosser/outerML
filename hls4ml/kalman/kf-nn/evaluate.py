"""kf-nn: models on a test set -> 1 sigma tables and paired-bootstrap W/T/L grids (kf-holistic/report.py boot, cell_mask, verdict, lut, corrected, errs; unchanged).
  evaluate.py TEST OUT.json [B=400]       TEST = g17 | pu ; reads nn_{TEST}_c0.npz (beam), nn_{TEST}_c1.npz (free d0), nn_prompt_train.npz and nn_disp_train.npz (LUT training, frozen), runs_beam/{8x8,16x16}, runs_d0/{8x8,16x16}
Models (error dicts of d0 [um], z0 [mm], phi [mrad], pT [% of true pT], eta [1e-4], as kf-holistic):
  FastFit (raw stubs), improved KF K4c, official KF, the last two + LUT (median error per charge sign, |eta| 0.2, |c| octile; trained on the new training sample, frozen: nothing is fitted on the test set),
  nets (fixed point, chosen on the holdout by NLL among 3 learning rates x 3 seeds): a = FastFit (best of a_cl, a_local, a_local_cl by holdout NLL), b_kf = improved KF params only, b = improved KF + covariance + chi2 + n stubs + layer pattern,
  c = b + per-stub residuals, d = official KF outputs + chi2 + n stubs; at 8x8 and 16x16.
Beam mode (z0, phi, pT, eta; 4 x 28 = 112 cells) and free mode (d0; 28 cells).  Cells with < 20 muons count as T."""
import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import build_nn as B
import report as HR

HERE = Path(__file__).resolve().parent
PT, BINS, REG, UNIT, s68 = HR.PT, HR.BINS, HR.REG, HR.UNIT, HR.s68
SIZES = ("8x8", "16x16")
SETS_A = ("a_cl", "a_local", "a_local_cl")
FAM = {"a": SETS_A, "b_kf": ("b_kf",), "b": ("b_cov",), "c": ("c_cov_res",), "d": ("d_off",)}
PAR_BEAM, PAR_FREE = ("z0", "phi", "pt", "eta"), ("d0",)
REFS = ("official KF", "improved KF + LUT")
NB = 400


def D_of(path):
    return {k: v for k, v in np.load(path).items()}


def pick(run_dir, target, sets):
    """best (lowest holdout NLL) net of `target` among the input sets `sets` -> (json meta, name)"""
    best = None
    for s in sets:
        for f in glob.glob(f"{run_dir}/{target}_{s}_lr*_seed*.json"):
            m = json.load(open(f))
            if best is None or m["best_hold_nll"] < best[0]["best_hold_nll"]:
                best = (m, f[:-5])
    return best


def net_params(D, base, preds, tgt):
    """corrected parameters [N,5] from one net's prediction of `tgt` (correction in the units of build_nn) on top of the base fit"""
    P = D["B"][:, base].copy()
    if tgt == "d0":
        P[:, 3] = P[:, 3] + preds * 1e-4
    elif tgt == "d0dir":
        P[:, 3] = preds * 1e-4
    elif tgt == "z0":
        P[:, 4] = P[:, 4] + preds * 1e-4
    elif tgt == "phi":
        P[:, 2] = P[:, 2] + preds * 1e-6
    elif tgt == "eta":
        P[:, 1] = P[:, 1] + preds * 1e-4
    elif tgt == "pt":  # target = 100 (pT_base / pT_true - 1)  ->  c_hat = c_base (1 + pred / 100)
        P[:, 0] = P[:, 0] * (1 + preds / 100)
    return P


def lut_err(Dtr, Dte, base, pars):
    """LUT trained on the training sample, applied unchanged"""
    Etr = HR.errs(Dtr, Dtr["B"][:, base])
    Ete = HR.errs(Dte, Dte["B"][:, base])
    return {t: (HR.corrected(Ete[t], HR.lut(Etr[t], Dtr["B"][:, base], Dte["B"][:, base]), t) if t in pars else np.full(len(Dte["pt"]), np.nan)) for t in B.TARGETS}


def models(test, mode):
    """-> D, {model: error dict}, info (net meta per model/param)"""
    c = 0 if mode == "beam" else 1
    pars = PAR_BEAM if mode == "beam" else PAR_FREE
    D = D_of(HERE / f"nn_{test}_c{c}.npz")
    Dtr = D_of(HERE / (os.environ.get("KFNN_TRP", "nn_prompt_train.npz") if mode == "beam" else os.environ.get("KFNN_TRD", "nn_disp_train.npz")))
    E, info = {}, {}
    for nm, b in (("FastFit", 0), ("improved KF", 1), ("official KF", 2)):
        E[nm] = HR.errs(D, D["B"][:, b])
    E["improved KF + LUT"] = lut_err(Dtr, D, 1, pars)
    E["official KF + LUT"] = lut_err(Dtr, D, 2, pars)
    E["FastFit + LUT"] = lut_err(Dtr, D, 0, pars)
    rdir = HERE / (os.environ.get("KFNN_BEAM", "runs_beam") if mode == "beam" else os.environ.get("KFNN_D0", "runs_d0"))
    for sz in SIZES:
        for fam, sets in FAM.items():
            P = np.full((len(D["pt"]), 5), np.nan)
            P[:] = D["B"][:, B.BASE_OF[fam[0]]]
            used = {}
            for t in pars:
                m = pick(f"{rdir}/{sz}", t, sets)
                if m is None:
                    break
                meta, f = m
                pred = np.load(f + ".npz")[f"{test}_fixed_pred"]
                Pt = net_params(D, B.BASE_OF[fam[0]], pred, t)
                col = {"d0": 3, "z0": 4, "phi": 2, "pt": 0, "eta": 1}[t]
                P[:, col] = Pt[:, col]
                sp = []  # spread over the 3 seeds at the chosen set and learning rate: 1 sigma of the error over all muons of the test set (not per bin)
                for sd in (42, 1337, 2024):
                    g = f"{rdir}/{sz}/{t}_{meta['inputs']}_lr{meta['lr']:g}_seed{sd}.npz"
                    if os.path.exists(g):
                        e = HR.errs(D, net_params(D, B.BASE_OF[fam[0]], np.load(g)[f"{test}_fixed_pred"], t))[t]
                        sp.append(float(s68(e)))
                ef = HR.errs(D, net_params(D, B.BASE_OF[fam[0]], np.load(f + ".npz")[f"{test}_float_pred"], t))[t]
                used[t] = dict(set=meta["inputs"], n_in=meta["n_in"], dsp=meta["dsp"], lr=meta["lr"], seed=meta["seed"], hold_nll=meta["best_hold_nll"], seed_s68_all=sp,
                               fixed_over_float_s68=float(s68(HR.errs(D, Pt)[t]) / s68(ef)))
            else:
                name = f"{fam} NN {sz}"
                E[name] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in HR.errs(D, P).items()}
                info[name] = used
        if mode == "free":  # train.py's own d0 target (true d0 directly) on the FastFit sets
            m = pick(f"{rdir}/{sz}", "d0dir", ("a_cl", "a_local_cl"))
            if m is not None:
                P = D["B"][:, 0].copy()
                P[:, 3] = np.load(m[1] + ".npz")[f"{test}_fixed_pred"] * 1e-4
                E[f"a NN-direct-d0 {sz}"] = {t: (v if t == "d0" else np.full(len(v), np.nan)) for t, v in HR.errs(D, P).items()}
                info[f"a NN-direct-d0 {sz}"] = dict(d0=dict(set=m[0]["inputs"], n_in=m[0]["n_in"], dsp=m[0]["dsp"], lr=m[0]["lr"], seed=m[0]["seed"], hold_nll=m[0]["best_hold_nll"]))
    return D, E, info


def task(a):
    mode, mname, ref, B_ = a
    HR.NB = B_
    D, E, common = _G["D"][mode], _G["E"][mode], _G["common"][mode]
    rng = np.random.default_rng(7)
    pars = PAR_BEAM if mode == "beam" else PAR_FREE
    cnt, cells = {"W": 0, "T": 0, "L": 0}, {}
    for gq in REG:
        for p in pars:
            for b in range(len(BINS)):
                m = common & HR.cell_mask(D, gq, b)
                d = HR.boot(E[mname][p][m], E[ref][p][m], rng)
                v = HR.verdict(d) if np.isfinite(d[0]) else "T"
                cnt[v] += 1
                cells[f"{p}|{gq}|{BINS[b]}"] = (v, None if not np.isfinite(d[3]) else round(float(d[3]), 4), int(m.sum()))
    return (mode, mname, ref), cnt, cells


_G = {}


def main():
    test, out = sys.argv[1], sys.argv[2]
    B_ = int(sys.argv[3]) if len(sys.argv) > 3 else NB
    res = {"test": test}
    Ds, Es, commons = {}, {}, {}
    for mode in ("beam", "free"):
        D, E, info = models(test, mode)
        pars = PAR_BEAM if mode == "beam" else PAR_FREE
        common = np.ones(len(D["pt"]), bool)
        for m in E:
            for p in pars:
                common &= np.isfinite(E[m][p])
        Ds[mode], Es[mode], commons[mode] = D, E, common
        res[mode] = dict(n_rows=int(len(D["pt"])), n_common=int(common.sum()), info=info)
        res[mode]["rows"] = {nm: {f"{p}|{gq}|{BINS[b]}": s68(E[nm][p][common & HR.cell_mask(D, gq, b)]) for p in pars for gq in REG for b in range(len(BINS))} for nm in E}
        res[mode]["median"] = {nm: {f"{p}|all|{BINS[b]}": float(np.nanmedian(E[nm][p][common & HR.cell_mask(D, "all", b)])) for p in pars for b in range(len(BINS))} for nm in E}
        res[mode]["n_cell"] = {f"{gq}|{BINS[b]}": int((common & HR.cell_mask(D, gq, b)).sum()) for gq in REG for b in range(len(BINS))}
    _G.update(D=Ds, E=Es, common=commons)
    tasks = [(mode, m, r, B_) for mode in ("beam", "free") for m in Es[mode] for r in REFS if m != r]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        outg = p.map(task, tasks, chunksize=1)
    for (mode, m, r), cnt, cells in outg:
        res[mode].setdefault("wtl", {})[f"{m} vs {r}"] = cnt
        res[mode].setdefault("cells", {})[f"{m} vs {r}"] = cells
    Path(out).write_text(json.dumps(res, default=float))
    for mode in ("beam", "free"):
        print(mode, res[mode]["n_rows"], res[mode]["n_common"])
        for k, v in res[mode]["wtl"].items():
            print(f"  {k}: {v['W']}/{v['T']}/{v['L']}")


if __name__ == "__main__":
    main()
