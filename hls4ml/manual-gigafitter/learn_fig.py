"""manual-gigafitter: binned medians of what the net after the fit learns -> learn_fig.json (plotted by make_figs.py as plots/nn3.pdf). Cluster, run.sh.
Per panel: x bins, and per bin the median of NN3's correction (seed mean over every 16x16 seed), of the deck Step 5 nets' own correction (mean of 10 seeds,
learn_vars; for pT the net's own relative change = deck / (1 + e_w/100)), and minus the median plain-fit error (the correction that would zero the median).
Corrections are added to the estimate: corrected error = error + correction. Units: d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4."""
import json

import numpy as np
import torch

import evaluate as EV
import gf as G
import learn_vars as LV

torch.set_num_threads(8)
V = {t: LV.load(t) for t in EV.PAR}


def resid_n1(t):
    """normal-direction residual of the innermost hit [um] (NN3 input res_n1, column 11 of gf.track_feats)"""
    te, _ = G.load(EV.HERE / "data" / f"{EV.SET[t]}.npz", torch.device("cpu"))
    G.cache(te, G.PAR.index(t), True)
    return te["t2c"][:, 11].numpy().astype(np.float64)


def panel(t, x, sel, edges, xs=1.0):
    v = V[t]
    m = sel & v["ok"] & np.isfinite(x)
    nn3, deck = v["nn3"].mean(0), v["deck"].mean(0)
    if t == "pt":
        deck = deck / (1 + v["e_w"] / 100)
    out = dict(x=[], n=[], nn3=[], deck=[], ideal=[], nn3_lo=[], nn3_hi=[])
    for a, b in zip(edges[:-1], edges[1:]):
        k = m & (x >= a) & (x < b)
        if k.sum() < 15:
            continue
        out["x"].append(float(np.median(x[k])) * xs)
        out["n"].append(int(k.sum()))
        out["nn3"].append(float(np.median(nn3[k])))
        out["deck"].append(float(np.median(deck[k])))
        out["ideal"].append(float(-np.median(v["e_plain"][k])))
        out["nn3_lo"], out["nn3_hi"] = out["nn3_lo"] + [float(np.percentile(nn3[k], 15.87))], out["nn3_hi"] + [float(np.percentile(nn3[k], 84.13))]
    return out


q = lambda x, s, n=20: np.unique(np.percentile(x[s], np.linspace(0, 100, n + 1)) + np.r_[np.zeros(n), 1e-9])
sym = lambda a: np.r_[-a[::-1], a[1:]]
d0 = V["d0"]
core = np.abs(d0["d0_fit"]) < 1500
P = {"d0_vs_d0fit": panel("d0", d0["d0_fit"], np.ones(len(core), bool), sym(np.array([0, 500, 1000, 1500, 1800, 2000, 2200, 2500, 3000, 4000.])), 1e-3),
     "d0_vs_c": panel("d0", d0["c"], core, q(d0["c"], core & d0["ok"])),
     "phi_vs_c": panel("phi", V["phi"]["c"], np.abs(V["phi"]["d0_fit"]) < 1500, q(V["phi"]["c"], (np.abs(V["phi"]["d0_fit"]) < 1500) & V["phi"]["ok"])),
     "pt_vs_abseta": panel("pt", np.abs(V["pt"]["eta_fit"]), np.ones(len(core), bool), np.linspace(0, 2.5, 21))}
R = sym(np.array([0, 250, 500, 1000, 2000, 5000, 10000, 30000.]))
for t in ("eta", "z0"):
    P[f"{t}_vs_resn1"] = panel(t, resid_n1(t), np.ones(len(V[t]["ok"]), bool), R, 1e-3)
P["seeds"] = {t: dict(nn3=V[t]["nn3_seeds"], deck=int(len(V[t]["deck"]))) for t in EV.PAR}
json.dump(P, open(EV.HERE / "learn_fig.json", "w"), indent=1)
for k, p in P.items():
    if k != "seeds":
        print(k, "bins", len(p["x"]), "n", sum(p["n"]), "| x", [round(a, 3) for a in p["x"][:3]], "... | nn3", [round(a, 2) for a in p["nn3"][:3]], "| ideal", [round(a, 2) for a in p["ideal"][:3]])
print(P["seeds"])
