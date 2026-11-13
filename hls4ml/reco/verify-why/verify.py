"""Independent re-scoring of reco-why (own code, no imports from reco-why / reco-improve / fpga-config).
Inputs: data_reco test sets, reco-why/ladder.npz, reco-improve/fits_test_*.npz, best_vs_sim_reco.npz, ladder.json, best_vs_sim.json, info.json.
Run from hls4ml: ../../venv/bin/python reco/verify-why/verify.py  -> reco/verify-why/verify.json"""
import json
from pathlib import Path
import numpy as np

B = Path(__file__).resolve().parents[2]  # hls4ml
R = B / "reco"
W = R / "reco-why"
out = {}


def s1(e):
    e = e[np.isfinite(e)]
    a, b = np.percentile(e, [15.87, 84.13])
    return float((b - a) / 2)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def err_from_offsets(o, d):
    """o [N,5] offsets from FastFit (d0 um, z0 um, phi urad, pT %, eta 1e-4) -> errors d0 um, z0 um, phi mrad, pT %, eta 1e-4"""
    X = d["X"]
    return dict(d0=1e4 * X[:, 3] + o[:, 0] - 1e4 * d["d0"],
                z0=1e4 * X[:, 4] + o[:, 1] - 1e4 * d["z0"],
                phi=1e-3 * (o[:, 2] - 1e6 * wrap(d["phi_t"] - X[:, 2])),
                pt=100 * (np.abs(d["c_t"]) / (np.abs(X[:, 0]) * (1 + o[:, 3] / 100)) - 1),
                eta=o[:, 4] - 1e4 * (d["eta_t"] - X[:, 1]))


def err_from_params(p, d):
    """p [N,5] absolute [c, eta, phi, d0, z0] -> errors (pT = pT_fit/pT_true - 1 = |c_t/c_fit| - 1)"""
    return dict(d0=1e4 * (p[:, 3] - d["d0"]), z0=1e4 * (p[:, 4] - d["z0"]), phi=1e3 * wrap(p[:, 2] - d["phi_t"]),
                pt=100 * (np.abs(d["c_t"] / p[:, 0]) - 1), eta=1e4 * (p[:, 1] - d["eta_t"]))


D = {k: dict(np.load(B / "fpga-config/data_reco" / f"{k}.npz")) for k in ("test_disp", "test_prompt")}
dd, dp = D["test_disp"], D["test_prompt"]
chk = {}
chk["n"] = [len(dd["pt"]), len(dp["pt"])]
chk["eta_min"] = float(dd["eta"].min())  # is the region eta already |eta|?
chk["same_track_pt_eta_ct"] = bool(np.array_equal(dd["pt"], dp["pt"]) and np.array_equal(dd["eta"], dp["eta"]) and np.array_equal(dd["c_t"], dp["c_t"]))
chk["disp_d0_cm_min_max_std"] = [float(dd["d0"].min()), float(dd["d0"].max()), float(dd["d0"].std())]
chk["prompt_d0_cm_absmax_std"] = [float(np.abs(dp["d0"]).max()), float(dp["d0"].std())]
chk["prompt_z0_eq_disp_z0_frac"] = float(np.mean(np.isclose(dd["z0"], dp["z0"])))
aeta = np.abs(dd["eta_t"])
chk["eta_col_vs_abs_eta_t_maxdiff"] = float(np.abs(np.abs(dd["eta"]) - aeta).max())
pt = dd["pt"].astype(np.float64)
G = {"all": np.ones(len(pt), bool), "barrel": aeta < 0.9}
for lo, hi in ((0, 30), (30, 65), (65, 100), (100, 135), (135, np.inf)):
    G[f"pT {lo}-{hi}"] = (pt >= lo) & (pt < hi)
chk["counts"] = {g: int(m.sum()) for g, m in G.items()}
bvs = json.loads((Path(__file__).parent / "best_vs_sim_copy.json").read_text())
chk["counts_match_best_vs_sim"] = list(chk["counts"].values()) == list(bvs["disp"]["counts"].values())
out["checks"] = chk

USE = dict(d0="test_disp", z0="test_prompt", phi="test_disp", pt="test_disp", eta="test_disp")
L = np.load(W / "ladder.npz")
LV = list(L["variants"])
F = {k: np.load(R / "reco-improve" / f"fits_{k}.npz") for k in USE.values()}
FV = list(F["test_disp"]["variants"])
cols = {}  # name -> set -> errors
for k in ("test_disp", "test_prompt"):
    for v in ("A0", "A", "B", "C1", "C2", "DL", "EL"):
        cols.setdefault(v, {})[k] = err_from_offsets(L[k][:, LV.index(v)], D[k])
    for v in ("R2 first", "R2 oracle", "R2 chosen", "FastFit"):
        cols.setdefault(v, {})[k] = err_from_offsets(F[k]["out"][:, FV.index(v), 5:10], D[k])
    # second route: absolute params
    for v in ("R2 first", "R2 chosen"):
        a = err_from_params(F[k]["out"][:, FV.index(v), :5], D[k])
        b = cols[v][k]
        chk[f"{k} {v} offsets-vs-params max |diff| per target"] = {t: float(np.nanmax(np.abs(a[t] - b[t]))) for t in a}
    chk[f"{k} rows"] = bool(np.array_equal(F[k]["rows"], np.arange(len(D[k]["pt"]))))
    dc = L[k][:300, LV.index("DC")]
    chk[f"{k} ladder DC vs fits R2 first (300 rows) max diff"] = float(np.nanmax(np.abs(dc - F[k]["out"][:300, FV.index("R2 first"), 5:10])))
    chk[f"{k} FastFit params vs dataset X max diff (c, eta, d0, z0)"] = np.abs(F[k]["out"][:, 0, [0, 1, 3, 4]] - D[k]["X"][:, [0, 1, 3, 4]]).max(0).tolist()
    chk[f"{k} failed (NaN) per variant"] = {v: int((~np.isfinite(np.c_[[cols[v][k][t] for t in USE]].T)).any(1).sum()) for v in cols}

# per-track equality vs best_vs_sim_reco.npz (their exported errors)
BV = np.load(R / "best_vs_sim_reco.npz")
for k in ("test_disp", "test_prompt"):
    for v in ("R2 first", "R2 chosen"):
        chk[f"{k} {v} vs best_vs_sim_reco max |diff|"] = {t: float(np.nanmax(np.abs(cols[v][k][t] - BV[f"{k}|{v}|{t}"].astype(np.float64)))) for t in USE}
    for c in ("pt", "c_t", "d0", "z0"):
        chk[f"{k} truth {c} equal to best_vs_sim_reco"] = bool(np.array_equal(D[k][c], BV[f"{k}|truth|{c}"]))

LJ = json.loads((W / "ladder.json").read_text())
res, worst = {}, 0.0
for v in cols:
    res[v] = {}
    for t, k in USE.items():
        e = cols[v][k][t]
        res[v][t] = {g: s1(e[m]) for g, m in G.items()}
        res[v][t]["half95_all"] = float(np.diff(np.percentile(e[np.isfinite(e)], [2.5, 97.5]))[0] / 2)
        if v in LJ["test"][k]:
            for g in G:
                ref = LJ["test"][k][v][t][g]
                worst = max(worst, abs(res[v][t][g] / ref - 1))
out["scores"] = res
chk["max rel diff vs ladder.json (all groups, all variants)"] = worst
# ratios the report quotes
r = lambda v, t, g="all": res[v][t][g]
out["derived"] = {
    "a->b": {t: r("B", t) / r("A", t) for t in USE},
    "d/b - 1 [%] all": {t: 100 * (r("R2 first", t) / r("B", t) - 1) for t in USE},
    "d/b - 1 [%] barrel": {t: 100 * (r("R2 first", t, "barrel") / r("B", t, "barrel") - 1) for t in USE},
    "d/b - 1 [%] pT 0-30": {t: 100 * (r("R2 first", t, "pT 0-30") / r("B", t, "pT 0-30") - 1) for t in USE},
    "d/b - 1 [%] pT 135-inf": {t: 100 * (r("R2 first", t, "pT 135-inf") / r("B", t, "pT 135-inf") - 1) for t in USE},
    "oracle d'/b - 1 [%] all": {t: 100 * (r("R2 oracle", t) / r("B", t) - 1) for t in USE},
    "1 - c1/d [%]": {t: 100 * (1 - r("C1", t) / r("R2 first", t)) for t in USE},
    "1 - c2/d [%]": {t: 100 * (1 - r("C2", t) / r("R2 first", t)) for t in USE},
    "chi2 recovery (d-e)/(d-d') [%] all": {t: 100 * (r("R2 first", t) - r("R2 chosen", t)) / (r("R2 first", t) - r("R2 oracle", t)) for t in USE},
    "chi2 recovery barrel [%]": {t: 100 * (r("R2 first", t, "barrel") - r("R2 chosen", t, "barrel")) / (r("R2 first", t, "barrel") - r("R2 oracle", t, "barrel")) for t in USE},
    "d'/d - 1 cost of first [%]": {t: 100 * (r("R2 first", t) / r("R2 oracle", t) - 1) for t in USE},
    "DL/d - 1 [%]": {t: 100 * (r("DL", t) / r("R2 first", t) - 1) for t in USE},
}
amb = F["test_disp"]["info"][:, list(F["test_disp"]["info_names"]).index("ambiguous")] > 0
out["derived"]["ambiguous tracks"] = int(amb.sum())
out["derived"]["d0 d / e on ambiguous, non-ambiguous"] = [s1(cols["R2 first"]["test_disp"]["d0"][amb]), s1(cols["R2 chosen"]["test_disp"]["d0"][amb]),
                                                          s1(cols["R2 first"]["test_disp"]["d0"][~amb]), s1(cols["R2 chosen"]["test_disp"]["d0"][~amb])]
# baselines
out["baselines"] = {"best_vs_sim R2 first / R2 chosen d0 all": [bvs["disp"]["param"]["d0"]["reco_all_by_variant"]["R2 first"], bvs["disp"]["param"]["d0"]["reco_all_by_variant"]["R2 chosen"]],
                    "best_vs_sim sim-net d0 all/barrel": [bvs["disp"]["param"]["d0"]["sim"]["all"], bvs["disp"]["param"]["d0"]["sim"]["barrel"]]}
# info shares, recomputed from the stored sigmas
I = json.loads((W / "info.json").read_text())
out["info_shares"] = {reg: {t: {v: 1 - (I[reg][t]["full"]["sigma"] / I[reg][t][v]["sigma"]) ** 2 for v in ("no PS-p", "no PS-s", "no 2S", "PS-p only")}
                            for t in ("z0", "eta")} for reg in ("all", "barrel", "|eta| 0.9-1.5", "|eta| >= 1.5")}
out["info_full_vs_ladder_d"] = {t: [I["all"][t]["full"]["sigma"], s1(cols["R2 first"]["test_prompt"][t])] for t in ("z0", "eta", "d0")}
(Path(__file__).parent / "verify.json").write_text(json.dumps(out, indent=1))
print(json.dumps(chk, indent=1))
for t in USE:
    print(t, USE[t])
    for v in ("A", "B", "C1", "C2", "R2 oracle", "R2 first", "R2 chosen", "DL", "EL"):
        x = res[v][t]
        print(f"  {v:10s} all {x['all']:9.4g} barrel {x['barrel']:9.4g} pT0-30 {x['pT 0-30']:9.4g} pT30-65 {x['pT 30-65']:9.4g} pT135+ {x['pT 135-inf']:9.4g}")
print(json.dumps(out["derived"], indent=1))
print(json.dumps(out["info_shares"], indent=1))
print(out["info_full_vs_ladder_d"])
