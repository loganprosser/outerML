"""manual-gigafitter/upgrade: the nets on U2 (runs/, filled by the jobs of jobs.txt) added to the table of evaluate_upgrade.py -> results_nets.json
Rows (same 12,126 tracks, same 100 cells, same bootstrap as evaluate_upgrade.py):
  'U2 + NN2', 'U2 + all three'              one net = mean over the 5 seeds of the 1 sigma per cell and of the W / T / L counts (as manual-gigafitter's paper)
  'U2 + NN2, 5-seed mean prediction' ...    the mean of the 5 seeds' test errors (for pT a relative error, so the mean error approximates the error of the mean prediction to second order, as evaluate_seeds.py)
Each against: U2 (the fit under the nets), U3 (U2 + 0-DSP LUT), U0 (the lower-sensor 2-step fit), manual-gigafitter's NN2 on U0 (seed-matched; mean prediction against mean prediction).
DSP = 1137 (U2) + ceil(multiplies x 22 / 108) per net summed over the five parameters, NN1 once per hit (10.38 hits per track), as manual-gigafitter/make_table.py.
Needs all five targets of a configuration; seeds present for all five.  --runs DIR / --out F / --label L: another run folder (test: manual-gigafitter/runs, which holds NN2 and all three on U0).
Run:  bash run.sh evaluate_nets.py"""
import argparse
import json
import math
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import evaluate as EV
import evaluate_upgrade as EU

HERE = Path(__file__).resolve().parent
NAME = re.compile(r"(?P<cfg>\w+?)_(?P<t>d0|z0|phi|pt|eta)_16x16_lr0.003_s(?P<s>\d+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--out", default=str(HERE / "results_nets.json"))
    ap.add_argument("--label", default="U2")
    a = ap.parse_args()
    EV.NB = 2000
    D = {n: dict(np.load(EU.MAN / "data" / f"{n}.npz")) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    E, _ = EU.load_rows()
    runs = {}
    for f in sorted(Path(a.runs).glob("*.json")):
        m = NAME.match(f.stem)
        if m and f.with_suffix(".npz").exists():
            runs.setdefault(m["cfg"], {}).setdefault(int(m["s"]), {})[m["t"]] = json.load(open(f)) | {"path": str(f.with_suffix(""))}
    new, info, summ = {}, {}, {}
    for cfg, lab in (("2", "NN2"), ("123", "all three")):
        full = [s for s, d in runs.get(cfg, {}).items() if set(d) == set(EV.PAR)]
        if not full:
            print(f"cfg {cfg}: no seed with all five targets in {a.runs}", flush=True)
            continue
        seeds = sorted(full)
        new[f"{a.label} + {lab}"] = {s: {t: np.load(runs[cfg][s][t]["path"] + ".npz")["test_e"].astype(np.float64) for t in EV.PAR} for s in seeds}
        new[f"{a.label} + {lab}, {len(seeds)}-seed mean prediction"] = {0: {t: np.mean([new[f"{a.label} + {lab}"][s][t] for s in seeds], 0) for t in EV.PAR}}
        info[lab] = dict(seeds=seeds, mults_seed1={t: runs[cfg][seeds[0]][t]["mults"] for t in EV.PAR}, nhits=runs[cfg][seeds[0]]["d0"]["nhits"])
        summ[lab] = {t: {s: dict(hold_loss=runs[cfg][s][t]["hold_loss"], train_loss=runs[cfg][s][t]["train_loss"], test_s68=runs[cfg][s][t]["test_s68"], skipped=runs[cfg][s][t]["skipped"],
                              time_s=runs[cfg][s][t].get("time_s"), steps=runs[cfg][s][t]["steps"]) for s in seeds} for t in EV.PAR}
    if not new:
        raise SystemExit("no complete runs")
    # manual-gigafitter's NN2 on U0, mean prediction
    E["NN2, 5-seed mean prediction"] = {0: {t: np.mean([E["NN2"][s][t] for s in EU.SEEDS], 0) for t in EV.PAR}}
    # study E's rows (recipe/recipe_fits.npz, per-track errors on the same tracks): U2F, U3F
    rf = np.load(EU.MAN / "recipe" / "recipe_fits.npz")
    for v in ("U2F", "U3F"):
        E[v] = {0: {t: np.where(np.isfinite(rf[f"{EU.EV.SET[t]}|{v}|e"][:, i]), rf[f"{EU.EV.SET[t]}|{v}|e"][:, i], np.nan) for i, t in enumerate(EV.PAR)}}
    ref_names = ["U0", "U2", "U3", "U2F", "U3F", "NN2", "NN2, 5-seed mean prediction"]
    E.update(new)
    EU._G.update(E=E, D=D)
    rows = {}
    for name, d in new.items():
        per = {s: EU.cell_s68(e, D) for s, e in d.items()}
        rows[name] = dict(seeds=sorted(per), s68={k: float(np.nanmean([per[s][k] for s in per])) for k in per[next(iter(per))]}, s68_seeds={str(s): per[s] for s in per} if len(per) > 1 else None)
    for rn in ref_names:
        per = {x: EU.cell_s68(e, D) for x, e in E[rn].items()}
        rows[rn] = dict(seeds=sorted(per), s68={k: float(np.nanmean([per[x][k] for x in per])) for k in per[next(iter(per))]}, s68_seeds=None)
    jobs = []
    for name, d in new.items():
        ens = "mean prediction" in name
        for s in d:
            for ref in ("U2", "U3", "U0", "U2F", "U3F"):
                jobs.append(((name, s), (ref, 0)))
            jobs.append(((name, s), ("NN2, 5-seed mean prediction", 0) if ens else ("NN2", s if s in E["NN2"] else 1)))
    for name in new:  # all three against NN2 on the same U2
        if "all three" in name and f"{a.label} + NN2" + name[len(f"{a.label} + all three"):] in new:
            nm = f"{a.label} + NN2" + name[len(f"{a.label} + all three"):]
            for s in new[name]:
                jobs.append(((name, s), (nm, s if s in new[nm] else 0)))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = dict(p.imap_unordered(EU.task, jobs, chunksize=1))
    out = dict(rows=rows, wtl={}, info=info, runs=summ, label=a.label, nb=EV.NB, dsp={})
    for (x, y), w in res.items():
        out["wtl"].setdefault(f"{x[0]}|vs|{y[0]}", {})[f"{x[1]}|{y[1]}"] = w
    for lab, i in info.items():
        out["dsp"][f"{a.label} + {lab}"] = EU.DSP["U2"] + EU.nets_dsp({t: dict(mults=i["mults_seed1"][t], nhits=i["nhits"]) for t in EV.PAR})
    json.dump(out, open(a.out, "w"), default=float)
    for name in new:
        print(f"{name:48s}", [round(rows[name]["s68"][f"{t}|all|all"], 4) for t in EV.PAR], flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
