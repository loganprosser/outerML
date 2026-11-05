"""Stage 7a: score every input x fit against the truth, on prompt tracks (fits do not shrink toward the prompt d0, so prompt = displaced
for them; reco-study checked this). Errors: d0, z0 [um]; phi [mrad]; pT: pT_pred / pT_true - 1 [%]; eta [1e-4]. 1σ resolution = half
the 15.87-84.13% interval; tails = fraction beyond 3 of those from the median. Overall, barrel (true |eta| < 0.9), per pT group
(0-30-65-100-135-inf GeV), per true |eta| bin of 0.2 within each pT group (the deck's per-bin plots).
Muon gun: also the rng-42 test tracks of every earlier study, checked against reco-study/lin.json (same fit recipe, same tracks).
Writes out/numbers_<sample>.json.

Run on lnx4555 from claude_autorun/outerML/hls4ml/reco/reco-pipeline:  PYTHONPATH=../../../small-NN ../../../../venv/bin/python evaluate.py muongun
"""
import json
import sys

import numpy as np

import config as CFG
import fit as FT

PT_EDGES = (0, 30, 65, 100, 135, np.inf)
PT_FINE = (2, 3, 5, 10, 30)  # ttbar tracks are mostly 2-5 GeV
GROUPS = dict(muongun=PT_EDGES, ttbar_pu200=(2, 3, 5, 10, 30, np.inf))  # pT groups of the per-|eta| breakdown and the plots
ETA_EDGES = np.round(np.arange(0, 2.61, 0.2), 2)
UNITS = dict(d0="um", z0="um", phi="mrad", pt="% (pT_pred / pT_true - 1)", eta="1e-4")
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def errors(p, truth):
    """per parameter, prediction - truth in the units above"""
    return dict(d0=1e4 * (p[:, 3] - truth[:, 3]), z0=1e4 * (p[:, 4] - truth[:, 4]), phi=1e3 * wrap(p[:, 2] - truth[:, 2]),
                pt=100 * (np.abs(truth[:, 0] / p[:, 0]) - 1), eta=1e4 * (p[:, 1] - truth[:, 1]))


def score(e):
    e = e[np.isfinite(e)]
    if len(e) < 20:
        return None
    w = s68(e)
    return dict(n=len(e), res=w, tails=float(np.mean(np.abs(e - np.median(e)) > 3 * w)), bias=float(np.median(e)))


def scores(e, pt, aeta, edges=PT_EDGES):
    out = dict(all=score(e), barrel=score(e[aeta < 0.9]), endcap=score(e[aeta >= 0.9]))
    for lo, hi in zip(PT_FINE[:-1], PT_FINE[1:]):
        out[f"pT {lo:g}-{hi:g}"] = score(e[(pt >= lo) & (pt < hi)])
    for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        out[f"pT {lo:g}-{hi:g}"] = score(e[(pt >= lo) & (pt < hi)])
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = (pt >= lo) & (pt < hi)
        out[f"pT {lo:g}-{hi:g} by eta"] = [dict(eta=float((a + b) / 2), **(score(e[g & (aeta >= a) & (aeta < b)]) or {"n": 0}))
                                           for a, b in zip(ETA_EDGES[:-1], ETA_EDGES[1:])]
    return out


def main():
    sample = sys.argv[1]
    T, F = np.load(CFG.OUT / f"tracks_{sample}.npz"), np.load(CFG.OUT / f"fits_{sample}.npz")
    truth, pt, aeta = T["truth"], T["pt"], np.abs(T["truth"][:, 1])
    subsets = {"all": np.ones(len(truth), bool), "prompt": np.abs(truth[:, 3]) < 0.1, "secondary": np.abs(truth[:, 3]) >= 0.1}  # |dxy| 1 mm
    if sample == "muongun":
        fittable = np.flatnonzero((T["lower"] >= 0).sum(1) >= 3)
        test = np.zeros(len(truth), bool)
        test[fittable[np.load(CFG.HERE.parents[1] / "hits-signal" / "data" / "split.npz")["test"]]] = True
        subsets["test"] = test
    out = dict(units=UNITS)
    for sub, m in subsets.items():
        out[sub] = {}
        for kind in FT.INPUTS:
            for meth in ("ff", "rob"):
                E = errors(F[f"{kind}_{meth}"][m], truth[m])
                out[sub][f"{kind} {meth}"] = dict(fitted=float(np.isfinite(F[f"{kind}_{meth}"][m]).all(1).mean()),
                                                  **{t: scores(e, pt[m], aeta[m], GROUPS[sample]) for t, e in E.items()})
    (CFG.OUT / f"numbers_{sample}.json").write_text(json.dumps(out, indent=1))
    for sub in subsets:
        print(f"{sample} [{sub}] 1σ resolution all (barrel); d0 z0 um, phi mrad, pT %, eta 1e-4")
        for k, v in out[sub].items():
            f = lambda x: f"{x['res']:.3g}" if x else "-"
            print(f"  {k:10s} fitted {v['fitted']:.3f} | " + " | ".join(f"{t} {f(v[t]['all'])} ({f(v[t]['barrel'])})" for t in UNITS))
    if sample == "muongun":  # same recipe and tracks as reco-study/lin.py on the prompt test tracks
        L = json.loads((CFG.HERE.parent / "reco-study" / "lin.json").read_text())["test_prompt"]
        for kind, ref in (("lower", "lower, odr 2 steps + removal"), ("both", "both, odr 2 steps + removal")):
            mine = {t: out["test"][f"{kind} rob"][t]["all"]["res"] for t in UNITS}
            theirs = {t: L[t][ref]["all"] for t in UNITS}
            print(f"check {kind}: pipeline vs reco-study/lin.py " + " | ".join(f"{t} {mine[t]:.4g} vs {theirs[t]:.4g}" for t in UNITS))


if __name__ == "__main__":
    main()
