"""manual-gigafitter/stubs: adds the net rows to the tables and the W/T/L of evaluate_stubs.py, once runs/ is filled (75 runs = cfg {2, 3, 123} x targets {z0, phi, pt, eta, d0} x seeds 1-5, 16x16, lr 3e-3).
  evaluate_nets.py g17|pu [B=400] [--runs DIR] [--cfgs 2,3,123] [--seeds 1,2,3,4,5]      -> results_nets_{test}.json, tables_nets_{test}.md
Net rows (one net = the five parameter nets of one cfg and seed; z0, phi, pt, eta nets from the beam-mode runs, d0 net from the free-mode run; a parameter without a run keeps the gigafit + Lorentz value and is flagged 'incomplete'):
  'NN{cfg} 16x16, one net (mean over seeds)': 1 sigma of each seed's row, averaged over the seeds (min and max in the json); W/T/L counts per seed, averaged over the seeds
  'NN{cfg} 16x16, 5-seed mean prediction': the per-muon error averaged over the seeds' errors, then 1 sigma and W/T/L (pT: mean of relative errors, an approximation to the error of the mean prediction)
W/T/L against the official KF, the improved KF + LUT, the gigafit + Lorentz that the nets start from, the gigafit + Lorentz + LUT and the Frankenstein c 16x16.  Every row on the same muons (the common set of evaluate_stubs.py with the net rows included; both counts are printed).
DSP = fit + nets, nets as manual-gigafitter/make_table.py nets_dsp: per parameter net ceil(NN1 mults x mean hits x 22/108) + ceil(NN2 mults x 22/108) + ceil(NN3 mults x 22/108), summed over the five parameters;
fit 265 (cost_gf.py: the gigafit on stubs counted as kf-improve/cost.py) or 392 (lin.py 'odr 2 steps'); the 5-seed mean prediction costs 5 x the nets."""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import cost_gf  # noqa: F401  (writes cost_gf.json)
import evaluate_stubs as ES

HERE = ES.HERE
HR = ES.HR
PAR = HR.K.PAR
LR, H = "0.003", "16x16"
LORS = "gigafit + Lorentz"
REF3 = (ES.OFF, ES.IMPL, LORS, ES.G_ROWS[2], ES.NAMES["c NN 16x16"])  # official KF, improved KF + LUT, gigafit + Lorentz, gigafit + Lorentz + LUT (0-DSP LUT), Frankenstein c 16x16


def args():
    a = sys.argv[1:]
    kw = {a[i]: a[i + 1] for i, x in enumerate(a) if x.startswith("--") and i + 1 < len(a)}
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    return pos, kw


def rpath(runs, cfg, t, s):
    return Path(runs) / f"{cfg}_{t}_{H}_lr{LR}_s{s}"


def nets_dsp(runs, cfg, s):
    """DSP of the five nets of (cfg, seed s) by the make_table.py nets_dsp rule; None if a run is missing"""
    tot = 0
    for t in PAR:
        f = Path(str(rpath(runs, cfg, t, s)) + ".json")
        if not f.exists():
            return None
        i = json.load(open(f))
        tot += math.ceil(i["mults"].get("nn1", 0) * i["nhits"] * 22 / 108) + math.ceil(i["mults"].get("nn2", 0) * 22 / 108) + math.ceil(i["mults"].get("nn3", 0) * 22 / 108)
    return tot


def fit_dsp(cost, cfgs, nets, k):
    """DSP by fit chain. A chain = one run of the 2-step fit (265 by cost.py counting, 392 lin.py). Beam mode (z0, phi, pT, eta) and free mode (d0) need one chain each.
    NN3 alone leaves the fit untouched: 2 chains (the same plain fit for all seeds). NN2 (and NN1, so NN123) change the hit variances / hits / prior of the fit of their own parameter: 5 chains, each with the extra C1 normal + solve
    before NN2 (counted as one Gauss-Newton step = half of the 2-step count; 'no C1' = lower bound). k seeds in the mean prediction: NN3 5 x nets on the 2 shared chains, NN2 / NN123 k x 5 chains."""
    out = {}
    for cfg, n in zip(cfgs, nets):
        for tag, fit in (("265", cost["beam"]["dsp_2steps"]), ("392", 392)):
            c1 = math.ceil(fit / 2) if tag == "392" else math.ceil(cost["beam"]["mults_2steps"] / 2 * 22 / 108)
            ch, c1n = (2, 0) if cfg == "3" else (5, 5)
            out.setdefault(cfg, dict(nets=n, chains=ch, c1_solves=c1n))
            out[cfg].update({f"fit_{tag}": fit, f"c1_{tag}": c1, f"total_{tag}": ch * fit + c1n * c1 + n, f"total_{tag}_no_c1": ch * fit + n,
                             f"mean_prediction_{tag}": (2 * fit + k * n) if cfg == "3" else k * (ch * fit + c1n * c1) + k * n,
                             f"mean_prediction_{tag}_no_c1": (2 * fit + k * n) if cfg == "3" else k * ch * fit + k * n})
        out[cfg]["mean_prediction_chains"] = 2 if cfg == "3" else k * 5
        out[cfg]["mean_prediction_nets"] = k * n
    out["base_rows"] = dict(chains=2, total_265=2 * cost["beam"]["dsp_2steps"], total_392=784)
    return out


def main():
    pos, kw = args()
    test, nb = pos[0], int(pos[1]) if len(pos) > 1 else 400
    runs = kw.get("--runs", str(HERE / "runs"))
    cfgs = kw.get("--cfgs", "2,3,123").split(",")
    seeds = [int(x) for x in kw.get("--seeds", "1,2,3,4,5").split(",")]
    key = "test_e" if test == "g17" else "pu_e"
    complete, used = {}, {}
    res = dict(test=test, B=nb, runs=runs)
    cost = json.load(open(HERE / "cost_gf.json"))
    for mode in ("beam", "free"):
        pars = ES.PB if mode == "beam" else ES.PF

        def add(E, idx, pars_, D):
            for cfg in cfgs:
                per = {}
                for s in seeds:
                    row, ok = {t: np.full(len(idx), np.nan) for t in PAR}, True
                    for t in pars:
                        f = Path(str(rpath(runs, cfg, t, s)) + ".npz")
                        if f.exists():
                            row[t] = ES.take(np.load(f)[key].astype(np.float64), idx)
                            used.setdefault((mode, cfg), set()).add((t, s))
                        else:
                            row[t], ok = E[LORS][t], False  # no run: keep the gigafit + Lorentz value
                    complete[(mode, cfg, s)] = ok
                    E[f"NN{cfg} seed{s}"] = row
                    per[s] = row
                E[f"NN{cfg} 16x16, 5-seed mean prediction"] = {t: (np.mean([per[s][t] for s in seeds], 0) if t in pars else np.full(len(idx), np.nan)) for t in PAR}

        base = ES.prepare(test, mode)
        ctx = ES.prepare(test, mode, extra=add)
        n_base_common, n_common = base["notes"]["n_common"], ctx["notes"]["n_common"]
        names = [n for n in ctx["E"] if n.startswith("NN")]
        sig = ES.sigma_tables(ctx)
        cells = [k for k in sig[ES.G_ROWS[0]]]
        rows = [n for n in ctx["E"] if n != "Cramer-Rao limit (L4m)"]
        w = ES.wtl(ctx, rows, nb, refs=REF3)
        wp = ES.per_param(w, ctx["pars"])
        agg_sig, agg_w, agg_wp = {}, {}, {}
        for cfg in cfgs:
            nm = f"NN{cfg} 16x16, one net (mean over seeds)"
            S = np.array([[sig[f"NN{cfg} seed{s}"][k] for k in cells] for s in seeds])
            agg_sig[nm] = {k: float(np.nanmean(S[:, i])) for i, k in enumerate(cells)}
            agg_sig[nm + " min"] = {k: float(np.nanmin(S[:, i])) for i, k in enumerate(cells)}
            agg_sig[nm + " max"] = {k: float(np.nanmax(S[:, i])) for i, k in enumerate(cells)}
            for ref in REF3:
                C = np.array([[w[f"NN{cfg} seed{s} vs {ref}"]["count"][v] for v in "WTL"] for s in seeds], float)
                agg_w[f"{nm} vs {ref}"] = dict(count={v: f"{C[:, i].mean():.1f}" for i, v in enumerate("WTL")}, min=C.min(0).tolist(), max=C.max(0).tolist(), per_seed=C.tolist(),
                                               cells_per_seed={str(s): w[f"NN{cfg} seed{s} vs {ref}"]["cells"] for s in seeds})
                agg_wp[f"{nm} vs {ref}"] = {p: {v: f"{np.mean([wp[f'NN{cfg} seed{s} vs {ref}'][p][v] for s in seeds]):.1f}" for v in "WTL"} for p in pars}
            en = f"NN{cfg} 16x16, 5-seed mean prediction"
            for ref in REF3:
                agg_w[f"{en} vs {ref}"] = dict(count=w[f"{en} vs {ref}"]["count"], cells=w[f"{en} vs {ref}"]["cells"])
                agg_wp[f"{en} vs {ref}"] = wp[f"{en} vs {ref}"]
        keepsig = {n: v for n, v in sig.items() if not n.startswith("NN") or n.startswith("NN") and "16x16" in n} | agg_sig
        keepsig = {n: v for n, v in keepsig.items() if not re.search(r" seed\d", n)}
        keepsig |= {n: v for n, v in sig.items() if n.endswith("5-seed mean prediction")}
        wtl_all = {k: v for k, v in w.items() if not re.search(r" seed\d", k)} | agg_w
        wp_all = {k: v for k, v in wp.items() if not re.search(r" seed\d", k)} | agg_wp
        dsp = fit_dsp(cost, cfgs, [nets_dsp(runs, cfg, s) for cfg in cfgs for s in seeds[:1]], len(seeds))
        res[mode] = dict(notes=ctx["notes"] | dict(n_common_without_nets=n_base_common), sigma=keepsig, sigma_per_seed={n: sig[n] for n in sig if re.search(r" seed\d", n)}, wtl=wtl_all, wtl_param=wp_all, dsp=dsp,
                         incomplete=sorted(f"{m}|NN{c}|seed{s}" for (m, c, s), ok in complete.items() if m == mode and not ok))
        print(mode, "common", n_common, "without nets", n_base_common, "incomplete", len(res[mode]["incomplete"]), flush=True)
        for k, v in agg_w.items():
            print("  ", k, v["count"])
    (HERE / f"results_nets_{test}.json").write_text(json.dumps(res, default=float))
    order = ES.ORDER + [f"NN{c} 16x16, one net (mean over seeds)" for c in cfgs] + [f"NN{c} 16x16, 5-seed mean prediction" for c in cfgs]
    ES.ORDER[:] = order
    (HERE / f"tables_nets_{test}.md").write_text("### 1 sigma, all |eta|, 2-5 GeV and >= 135 GeV\n\n" + ES.summary_md(res) + "\n" + ES.md_tables(res, test) + "\n\n### DSP (fit + five nets)\n\n" + dsp_md(res))


def dsp_md(res):
    L = ["| model | fit chains | nets [DSP] | total, fit 265 [DSP] | no C1 [DSP] | total, fit 392 (lin.py) [DSP] |", "|---|---|---|---|---|---|"]
    for cfg, d in res["beam"]["dsp"].items():
        if cfg == "base_rows":
            continue
        L.append(f"| NN{cfg} 16x16, one net | {d['chains']} | {d['nets']} | {d['total_265']} | {d['total_265_no_c1']} | {d['total_392']} |")
        L.append(f"| NN{cfg} 16x16, 5-seed mean prediction | {d['mean_prediction_chains']} | {d['mean_prediction_nets']} | {d['mean_prediction_265']} | {d['mean_prediction_265_no_c1']} | {d['mean_prediction_392']} |")
    return "\n".join(L)


if __name__ == "__main__":
    main()
