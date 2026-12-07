"""verifier: independent recomputation of the net rows of results_nets_{g17,pu}.json from runs/*.npz (bash run.sh verify/vnn.py g17|pu|scan)"""
import json
import re
import sys
from pathlib import Path

import numpy as np

import evaluate_stubs as ES
import report as HR

HERE = ES.HERE
RUNS = HERE / "runs"
OUT = HERE / "verify"


def q(x):  # own 1 sigma
    x = x[np.isfinite(x)]
    p = np.percentile(x, [15.87, 84.13])
    return (p[1] - p[0]) / 2


def scan():
    rows, bad = [], []
    for f in sorted(RUNS.glob("*.json")):
        j = json.load(open(f))
        m = re.match(r"(\d+)_(\w+)_16x16_lr0.003_s(\d)$", f.stem)
        ok_name = m and m.group(1) == j["cfg"] and m.group(2) == j["target"] and int(m.group(3)) == j["seed"] and j["hidden"] == [16, 16] and abs(j["lr"] - 3e-3) < 1e-12
        losses = {k: j.get(k) for k in ("train_loss", "hold_loss", "test_loss", "pu_loss", "hold_s68", "test_s68", "pu_s68")}
        nonfin = [k for k, v in losses.items() if v is None or not np.isfinite(v)]
        curve_nonfin = sum(1 for c in j["curve"] if not all(np.isfinite(c[1:])))
        last = j["curve"][-1][0] if j["curve"] else None
        rows.append(dict(name=f.stem, steps=j["steps"], last_curve_step=last, skipped=j["skipped"], name_ok=bool(ok_name), nonfinite=nonfin, curve_nonfinite=curve_nonfin,
                         bad={k: j.get(k) for k in ("hold_bad", "test_bad", "pu_bad")}, mults=j["mults"], nhits=j["nhits"], mode=j["mode"],
                         npz=(RUNS / (f.stem + ".npz")).exists(), n_train=j["n_train"]))
    exp = {f"{c}_{t}_16x16_lr0.003_s{s}" for c in ("2", "3", "123") for t in ("z0", "phi", "pt", "eta", "d0") for s in range(1, 6)}
    have = {r["name"] for r in rows}
    json.dump(dict(rows=rows, missing=sorted(exp - have), extra=sorted(have - exp)), open(OUT / "vnn_scan.json", "w"), indent=0, default=float)
    print("runs", len(rows), "missing", sorted(exp - have), "extra", sorted(have - exp))
    print("steps!=8000", [r["name"] for r in rows if r["steps"] != 8000 or r["last_curve_step"] != 8000])
    print("skipped>0", [(r["name"], r["skipped"]) for r in rows if r["skipped"]])
    print("nonfinite fields", [(r["name"], r["nonfinite"], r["curve_nonfinite"]) for r in rows if r["nonfinite"] or r["curve_nonfinite"]])
    print("name mismatch", [r["name"] for r in rows if not r["name_ok"]], "npz missing", [r["name"] for r in rows if not r["npz"]])
    print("mode wrong", [r["name"] for r in rows if (r["mode"] == "free") != r["name"].split("_")[1].startswith("d0")])
    # mults / nhits identical across seeds?
    by = {}
    for r in rows:
        k = r["name"].rsplit("_s", 1)[0]
        by.setdefault(k, set()).add((json.dumps(r["mults"], sort_keys=True), round(r["nhits"], 9)))
    print("mults/nhits differ across seeds", [k for k, v in by.items() if len(v) > 1])
    import math
    for c in ("2", "3", "123"):
        tot = []
        for s in range(1, 6):
            t_ = 0
            for t in ("z0", "phi", "pt", "eta", "d0"):
                r = next(x for x in rows if x["name"] == f"{c}_{t}_16x16_lr0.003_s{s}")
                mm = r["mults"]
                t_ += math.ceil(mm.get("nn1", 0) * r["nhits"] * 22 / 108) + math.ceil(mm.get("nn2", 0) * 22 / 108) + math.ceil(mm.get("nn3", 0) * 22 / 108)
            tot.append(t_)
        r0 = [x for x in rows if x["name"].startswith(f"{c}_") and x["name"].endswith("_s1")]
        print("cfg", c, "nets DSP per seed", tot, "mults", [(x["name"], x["mults"], round(x["nhits"], 3)) for x in r0])


def ev(test):
    R = json.load(open(HERE / f"results_nets_{test}.json"))
    key = "test_e" if test == "g17" else "pu_e"
    out = {}
    for mode in ("beam", "free"):
        pars = ES.PB if mode == "beam" else ES.PF
        ctx = ES.prepare(test, mode)
        D, E, cm, idx = ctx["D"], ctx["E"], ctx["common"], ctx["idx"]
        out[f"{mode}_n_common_base"] = int(cm.sum())
        pt = D["pt"]
        edges = HR.PT
        nets = {}
        for c in ("2", "3", "123"):
            for s in range(1, 6):
                for t in pars:
                    z = np.load(RUNS / f"{c}_{t}_16x16_lr0.003_s{s}.npz")
                    e = ES.take(z[key].astype(np.float64), idx)
                    nets[(c, s, t)] = e
                    out.setdefault(f"{mode}_nonfinite_on_common", {})[f"{c}|{t}|s{s}"] = int((~np.isfinite(e[cm])).sum())
                    if test == "g17" and c == "3" and s == 1:  # NN3 = base + correction: base must equal the gigafit + Lorentz row
                        base = ES.take((z["test_e"] - z["test_nn3"]).astype(np.float64), idx)
                        d = np.abs(base - E["gigafit + Lorentz"][t])[cm]
                        out[f"{mode}_nn3_base_minus_lorentz_row_{t}"] = dict(max=float(np.nanmax(d)), p99=float(np.nanpercentile(d, 99)))
        # own 1 sigma: all |eta|, every pT bin
        sig = {}
        for b in range(len(edges) - 1):
            m = cm & (pt >= edges[b]) & (pt < edges[b + 1])
            bn = HR.BINS[b]
            for t in pars:
                for c in ("2", "3", "123"):
                    per = [q(nets[(c, s, t)][m]) for s in range(1, 6)]
                    mp = q(np.mean([nets[(c, s, t)] for s in range(1, 6)], 0)[m])
                    k = f"{t}|all|{bn}"
                    one = f"NN{c} 16x16, one net (mean over seeds)"
                    rep = R[mode]["sigma"][one][k], R[mode]["sigma"][one + " min"][k], R[mode]["sigma"][one + " max"][k], R[mode]["sigma"][f"NN{c} 16x16, 5-seed mean prediction"][k]
                    mine = np.mean(per), min(per), max(per), mp
                    sig[f"NN{c}|{k}"] = dict(mine=[float(x) for x in mine], json=[float(x) for x in rep], maxreldiff=float(max(abs(a / b - 1) for a, b in zip(mine, rep))))
                for nm in ("gigafit + Lorentz", "gigafit + Lorentz + LUT", "official KF", "improved KF + LUT", "Frankenstein c 16x16"):
                    sig[f"{nm}|{t}|all|{bn}"] = dict(mine=float(q(E[nm][t][m])), json=float(R[mode]["sigma"][nm][f"{t}|all|{bn}"]))
        out[f"{mode}_sigma"] = sig
        out[f"{mode}_sigma_maxreldiff"] = max(v["maxreldiff"] for v in sig.values() if "maxreldiff" in v)
        out[f"{mode}_n_cell_all"] = {HR.BINS[b]: int((cm & (pt >= edges[b]) & (pt < edges[b + 1])).sum()) for b in range(len(edges) - 1)}
        # W/T/L recompute: NN123 and NN2 per seed vs gigafit + Lorentz + LUT, kf-holistic boot/verdict, rng 7 (exact) and rng 11 (seed sensitivity)
        HR.NB = R["B"]
        ref = "gigafit + Lorentz + LUT"
        for c in ("123", "2"):
            for seed in (7, 11):
                cnts = []
                for s in range(1, 6):
                    rng = np.random.default_rng(seed)
                    cnt = {"W": 0, "T": 0, "L": 0}
                    for g in HR.REG:
                        for t in pars:
                            for b in range(len(HR.BINS)):
                                m = cm & HR.cell_mask(D, g, b)
                                d = HR.boot(nets[(c, s, t)][m], E[ref][t][m], rng)
                                cnt[HR.verdict(d) if np.isfinite(d[0]) else "T"] += 1
                    cnts.append([cnt[v] for v in "WTL"])
                C = np.array(cnts, float)
                rep = R[mode]["wtl"][f"NN{c} 16x16, one net (mean over seeds) vs {ref}"]
                out[f"{mode}_wtl_NN{c}_vs_LUT_seed{seed}"] = dict(per_seed=cnts, mean=C.mean(0).round(2).tolist(), json_mean=rep["count"], json_per_seed=rep.get("per_seed"))
        print(mode, "done", flush=True)
    json.dump(out, open(OUT / f"vnn_{test}.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if "sigma" not in k or "maxrel" in k}, default=float, indent=0)[:6000])


if __name__ == "__main__":
    scan() if sys.argv[1] == "scan" else ev(sys.argv[1])
