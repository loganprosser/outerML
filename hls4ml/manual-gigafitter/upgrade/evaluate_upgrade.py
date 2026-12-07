"""manual-gigafitter/upgrade: the table of the fit upgrades on manual-gigafitter's test tracks and its 100 cells (5 parameters x 4 |eta| regions x 5 pT groups, evaluate_seeds.py's cells and masks,
paired bootstrap of the 1 sigma difference over tracks, NB = 2000 resamples, 95 % interval; W / T / L = better / tie / worse; rng seeded by crc32 of the comparison).
Rows (every one on the same 12,126 tracks; d0, phi, pT, eta on test_disp, z0 on test_prompt, as manual-gigafitter):
  mine (fits.npz):  U0 U1 U2 U2L U3 U4 U4b        (fits_upgrade.py)
  earlier studies (ref.npz): R2 (converged robust, both sensors), R2 + LUT, R2 chosen + LUT (truth-matched candidate lists, NOT FPGA-realistic; test_disp tracks for all five parameters),
                    limit (Cramer-Rao, both sensors, calibrated errors + scattering; the 1 sigma of the mixture of the per-track Gaussians, no draws) and limit 'both' (stated errors, no scattering)
  manual-gigafitter's runs/: plain (= U0, checked), NN2 and all three (16x16, lr 3e-3, seeds 1-5; one net = mean over seeds), the deck's Step 5 nets (10 single nets)
  upgrade runs/ (evaluate_nets.py adds them): NN2 / all three on U2.
Output results_upgrade.json, tables.md.   Run:  bash run.sh evaluate_upgrade.py   (RI_PROCS processes, default 24)"""
import json
import math
import os
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

import evaluate as EV

HERE = Path(__file__).resolve().parent
PAR = EV.PAR
MAN = EV.HERE  # manual-gigafitter
SEEDS = (1, 2, 3, 4, 5)
CELLS = [(t, g, b) for t in PAR for g in EV.REG for b in range(len(EV.BINS))]
FMT = dict(d0="{:.1f}", z0="{:.3f}", phi="{:.3f}", pt="{:.2f}", eta="{:.2f}")
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
_G = {}


def dsp_fit(slots, steps):
    """reco-study/lin.py counting: ceil((150 multiplies per hit + 60) x steps x 22 tracks / 108 clocks)"""
    return math.ceil((150 * slots + 60) * steps * 22 / 108)


DSP = dict(U0=dsp_fit(6, 2), U1=dsp_fit(12, 2), U2=dsp_fit(12, 3), U2L=dsp_fit(6, 3), U3=dsp_fit(12, 3), U4=dsp_fit(9, 3), U4b=dsp_fit(15, 3))


def nets_dsp(info):
    """manual-gigafitter/make_table.py nets_dsp: ceil(multiplies x 22 / 108) per net, NN1 once per hit (mean hits per track), summed over the five parameters"""
    return sum(math.ceil(i["mults"].get("nn1", 0) * i["nhits"] * 22 / 108) + math.ceil(i["mults"].get("nn2", 0) * 22 / 108) + math.ceil(i["mults"].get("nn3", 0) * 22 / 108)
               for i in info.values())


def cell_s68(E, D):
    """E: {t: errors}, D: {set: {pt, eta}} -> {'t|region|bin': s68, 't|region|all': s68}"""
    out = {f"{t}|{g}|{EV.BINS[b]}": EV.s68(E[t][EV.cell_mask(D[EV.SET[t]], g, b)]) for t, g, b in CELLS}
    return out | {f"{t}|{g}|all": EV.s68(E[t][EV.REG[g](D[EV.SET[t]]["eta"])]) for t in PAR for g in EV.REG}


def mixture_s68(sig):
    """(P84.13 - P15.87) / 2 of a mixture of zero-mean Gaussians with widths sig (exact: P84.13 solves mean(Phi(x / sig)) = 0.8413)"""
    sig = sig[np.isfinite(sig) & (sig > 0)]
    if len(sig) < 20:
        return float("nan")
    q = ndtr(1.0)
    return float(brentq(lambda x: ndtr(x / sig).mean() - q, 0.0, 10 * sig.max()))


def limit_cells(sig, D):
    f = {t: sig[:, i] for i, t in enumerate(PAR)}
    out = {f"{t}|{g}|{EV.BINS[b]}": mixture_s68(f[t][EV.cell_mask(D[EV.SET[t]], g, b)]) for t, g, b in CELLS}
    return out | {f"{t}|{g}|all": mixture_s68(f[t][EV.REG[g](D[EV.SET[t]]["eta"])]) for t in PAR for g in EV.REG}


def wtl(a, b, rng):
    """cells of a against reference b: paired bootstrap per cell -> counts, per parameter, verdict per cell"""
    cnt, per, cells = {"W": 0, "T": 0, "L": 0}, {t: {"W": 0, "T": 0, "L": 0} for t in PAR}, {}
    for t, g, bn in CELLS:
        m = EV.cell_mask(_G["D"][EV.SET[t]], g, bn)
        x = EV.boot(a[t][m], b[t][m], rng)
        v = EV.verdict(x) if np.isfinite(x[0]) else "T"
        cnt[v] += 1
        per[t][v] += 1
        cells[f"{t}|{g}|{EV.BINS[bn]}"] = v
    return dict(all=cnt, per=per, cells=cells)


def task(a):
    (name, s), (ref, rs) = a
    E, R = _G["E"][name][s], _G["E"][ref][rs]
    return a, wtl(E, R, np.random.default_rng(zlib.crc32(f"{name}|{s}|{ref}|{rs}{os.environ.get('RI_SALT', '')}".encode())))


def load_rows():
    """name -> {seed: {t: errors}} (seed 0 = a single row)"""
    E = {}
    f = np.load(HERE / "fits.npz")
    r = np.load(HERE / "ref.npz")
    for v in ("U0", "U1", "U2", "U2L", "U3", "U4", "U4b"):
        E[v] = {0: {t: np.where(np.isfinite(f[f"{EV.SET[t]}|{v}|e"][:, i]), f[f"{EV.SET[t]}|{v}|e"][:, i], np.nan) for i, t in enumerate(PAR)}}
    for k, lab in (("R2", "R2"), ("R2lut", "R2 + LUT")):
        E[lab] = {0: {t: r[f"{EV.SET[t]}|{k}|e"][:, i] for i, t in enumerate(PAR)}}
    E["R2 chosen + LUT"] = {0: {t: r["test_disp|R2chosen|e"][:, i] for i, t in enumerate(PAR)}}
    for cfg, lab in (("0", "plain"), ("2", "NN2"), ("123", "all three")):
        E[lab] = {s: {t: np.load(MAN / "runs" / f"{cfg}_{t}_16x16_lr0.003_s{s}.npz")["test_e"].astype(np.float64) for t in PAR} for s in (SEEDS if cfg != "0" else (1,))}
    import learn_vars as LV
    E["deck one net"] = {i + 1: d for i, d in enumerate(LV._deck_errors())}
    return E, r


def main():
    EV.NB = 2000
    D = {n: dict(np.load(MAN / "data" / f"{n}.npz")) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    E, r = load_rows()
    n_tr = {n: len(D[n]["pt"]) for n in D}
    # checks: plain = U0 per track; every row has the same number of tracks
    chk = {t: float(np.nanmax(np.abs(E["plain"][1][t] - E["U0"][0][t]))) for t in PAR}
    print("max |plain (manual-gigafitter runs/0_*) - U0| per track:", chk, flush=True)
    for name, d in E.items():
        for s, e in d.items():
            assert all(len(e[t]) == n_tr[EV.SET[t]] for t in PAR), (name, s)
    _G.update(E=E, D=D)
    rows = {}
    for name, d in E.items():
        per = {s: cell_s68(e, D) for s, e in d.items()}
        keys = list(per[next(iter(per))])
        rows[name] = dict(seeds=sorted(per), s68={k: float(np.nanmean([per[s][k] for s in per])) for k in keys}, s68_seeds={str(s): per[s] for s in per} if len(per) > 1 else None)
    lim = {"limit": r["limit|cal+ms|sigma"], "limit (stated errors, no scattering)": r["limit|both|sigma"]}
    for name, sig in lim.items():
        rows[name] = dict(seeds=[0], s68=limit_cells(sig, D), s68_seeds=None)
    ours = [v for v in ("U0", "U1", "U2", "U2L", "U3", "U4", "U4b", "R2", "R2 + LUT", "R2 chosen + LUT")]
    refs = ["NN2", "all three", "deck one net"]
    jobs = []
    for name in ours[1:] + refs:  # vs U0
        for s in E[name]:
            jobs.append(((name, s), ("U0", 0)))
    for name in ours:  # vs U0 + NN2 (5 seeds)
        for s in E[name]:
            for rs in SEEDS:
                jobs.append(((name, s), ("NN2", rs)))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = dict(p.imap_unordered(task, jobs, chunksize=1))
    out = dict(rows=rows, tracks=n_tr, cells=len(CELLS), nb=EV.NB, plain_vs_U0_max_abs=chk, dsp=DSP, wtl={})
    for (a, b), w in res.items():
        out["wtl"].setdefault(f"{a[0]}|vs|{b[0]}", {})[f"{a[1]}|{b[1]}"] = w
    R = json.load(open(MAN / "results.json"))
    out["dsp"]["plain"] = 392
    out["dsp"]["NN2"] = 392 + nets_dsp(R["info"]["2|16x16|0.003"])
    out["dsp"]["all three"] = 392 + nets_dsp(R["info"]["123|16x16|0.003"])
    out["dsp"]["deck one net"] = 392 + sum(i["dsp"] for i in R["info"]["deck5"].values())
    json.dump(out, open(HERE / os.environ.get("RI_OUT", "results_upgrade.json"), "w"), default=float)
    print("wrote results_upgrade.json", flush=True)


if __name__ == "__main__":
    main()
