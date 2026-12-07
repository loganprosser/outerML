"""Study E: table on the 12,126 test tracks and the 100 cells (evaluate_upgrade.py's machinery imported, not copied: cells, masks, paired bootstrap NB = 2000, crc32-seeded rng).
Rows: U0 U2 U3 (upgrade/fits.npz), U2F U3F U3Fnopt U0F U2LF U2LFd (recipe_fits.npz), limit (upgrade/ref.npz), NN2 (manual-gigafitter runs, 5 seeds, one net = mean over seeds), deck one net (10 nets).
W/T/L of every row vs U0, U2, U3, U2F and vs U0 + NN2 (per-seed W/T/L averaged over the 5 NN2 seeds; for a one-net row, also over its own seeds).
-> recipe.json (all numbers), tables.md.   Run: RI_PROCS=28 bash run.sh rev.py"""
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import evaluate as EV
import evaluate_upgrade as EU

HERE = Path(__file__).resolve().parent
PAR, SEEDS = EU.PAR, EU.SEEDS
ROWS = ["U0", "U2", "U3", "U2F", "U3F", "U3Fnopt", "U0F", "U2LF", "U2LFd", "NN2", "deck one net"]
REFS = ["U0", "U2", "U3", "U2F"]
LABEL = {"U0": "U0: lower sensor, 2 steps", "U2": "U2: both sensors, 2 steps + chi2 removal + 1 step", "U3": "U3: U2 + LUT", "U2F": "U2F: U2 + field correction",
         "U3F": "U3F: U2F + LUT", "U3Fnopt": "U3F without the pT part of the LUT", "U0F": "U0F: U0 + field correction (study D 'fix')", "U2LF": "U2LF: lower sensor, 2 steps + removal + 1 step, + field (study D 'fixrm' with the 3rd step always)",
         "U2LFd": "U2LFd: as study D 'fixrm' (3rd step only after a removal)", "NN2": "U0 + NN2 (16x16), one net", "deck one net": "deck Step 5, one net", "limit": "limit: Cramer-Rao, both sensors"}
ETA = [0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4]


def field_dsp(hits, evals):
    """study D's count: per field evaluation 6 per hit (1 table interpolation + 5 multiplications) + 6 per track; x 22 tracks / 108 clocks"""
    return math.ceil((6 * hits + 6) * evals * 22 / 108)


def main():
    EV.NB = 2000
    D = {n: dict(np.load(EV.HERE / "data" / f"{n}.npz")) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    E, r = EU.load_rows()
    R = np.load(HERE / "recipe_fits.npz")
    for v in ("U2F", "U3F", "U3Fnopt", "U0F", "U2LF", "U2LFd"):
        E[v] = {0: {t: np.where(np.isfinite(R[f"{EV.SET[t]}|{v}|e"][:, i]), R[f"{EV.SET[t]}|{v}|e"][:, i], np.nan) for i, t in enumerate(PAR)}}
    E = {k: E[k] for k in ROWS}
    n_tr = {n: len(D[n]["pt"]) for n in D}
    for name, d in E.items():
        for s, e in d.items():
            assert all(len(e[t]) == n_tr[EV.SET[t]] for t in PAR), (name, s)
    nonfin = {n: {t: int((~np.isfinite(E[n][0][t])).sum()) for t in PAR} for n in ROWS if n in ("U0", "U2", "U3", "U2F", "U3F", "U0F", "U2LF")}
    EU._G.update(E=E, D=D)
    rows = {}
    for name, d in E.items():
        per = {s: EU.cell_s68(e, D) for s, e in d.items()}
        keys = list(per[next(iter(per))])
        rows[name] = dict(seeds=sorted(per), s68={k: float(np.nanmean([per[s][k] for s in per])) for k in keys},
                          s68_sd_over_seeds={k: float(np.std([per[s][k] for s in per], ddof=1)) for k in keys} if len(per) > 1 else None)
    rows["limit"] = dict(seeds=[0], s68=EU.limit_cells(r["limit|cal+ms|sigma"], D), s68_sd_over_seeds=None)
    jobs = []
    for name in ROWS:
        for ref in REFS:
            if name == ref:
                continue
            for s in E[name]:
                jobs.append(((name, s), (ref, 0)))
        if name != "NN2":
            for s in E[name]:
                for rs in SEEDS:
                    jobs.append(((name, s), ("NN2", rs)))
    with Pool(int(os.environ.get("RI_PROCS", 28))) as p:
        res = dict(p.imap_unordered(EU.task, jobs, chunksize=1))
    wtl = {}
    for (a, b), w in res.items():
        wtl.setdefault(f"{a[0]}|vs|{b[0]}", {})[f"{a[1]}|{b[1]}"] = w
    # DSP
    Rj = json.load(open(EV.HERE / "results.json"))
    dsp = dict(U0=EU.DSP["U0"], U2=EU.DSP["U2"], U3=EU.DSP["U3"], U2L=EU.DSP["U2L"])
    dsp_field = dict(U0F=field_dsp(6, 2), U2LF=field_dsp(6, 3), U2LFd=field_dsp(6, 3), U2F=field_dsp(12, 3), U3F=field_dsp(12, 3), U3Fnopt=field_dsp(12, 3))
    dsp |= dict(U0F=dsp["U0"] + dsp_field["U0F"], U2LF=dsp["U2L"] + dsp_field["U2LF"], U2LFd=dsp["U2L"] + dsp_field["U2LFd"], U2F=dsp["U2"] + dsp_field["U2F"], U3F=dsp["U2"] + dsp_field["U3F"],
                U3Fnopt=dsp["U2"] + dsp_field["U3Fnopt"])
    dsp["NN2"] = 392 + EU.nets_dsp(Rj["info"]["2|16x16|0.003"])
    dsp["deck one net"] = 392 + sum(i["dsp"] for i in Rj["info"]["deck5"].values())
    # median pT error per true |eta| bin (test_disp)
    ae = np.abs(D["test_disp"]["eta"])
    med = {}
    for v in ("U0", "U2", "U2F", "U3F"):
        e = E[v][0]["pt"]
        med[v] = [dict(lo=ETA[i], hi=ETA[i + 1], n=int(((ae >= ETA[i]) & (ae < ETA[i + 1]) & np.isfinite(e)).sum()),
                       median=float(np.median(e[(ae >= ETA[i]) & (ae < ETA[i + 1]) & np.isfinite(e)]))) for i in range(len(ETA) - 1)]
    lut = json.load(open(HERE / "lut_f.json"))
    out = dict(date="2026-12-02", tracks=n_tr, cells=len(EU.CELLS), nb=EV.NB, rows=rows, wtl=wtl, dsp=dsp, dsp_field=dsp_field, median_pt_error_by_abs_eta=med, nonfinite_test_errors=nonfin,
               lut_train_n={t: lut[t]["n"] for t in lut}, train_info=json.load(open(HERE / "train_info.json")))
    json.dump(out, open(HERE / "recipe_raw.json", "w"), default=float)
    print("wrote recipe_raw.json")


if __name__ == "__main__":
    main()
