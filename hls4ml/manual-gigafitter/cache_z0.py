"""manual-gigafitter: what the net after the fit learns for z0 -> learn_z0.json, plots/learn_z0.pdf (run through run.sh, CPU only: bash run.sh learn_z0.py)
Correction = net estimate - plain estimate on test_prompt (z0 mm). NN3 = this study's NN3 alone 16x16, seeds 1-3 (seed mean); deck = deck Step 5, 10 seeds (seed mean).
Out-of-sample = fit on a random half A, R^2 = 1 - SS_res / SS_tot (about the held-out mean) on the other half B. Model selection uses A only (A1 -> A2).
Tables: quantile-binned medians (20 bins in 1D, 10 x 10 in 2D, bin edges from the fitting half).
Numbers go to learn_z0.json; 1 sigma = evaluate.s68."""
import itertools
import json

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingRegressor as GBR

import evaluate as EV
import gf as G
import learn_vars as LV
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
torch.set_num_threads(8)
HERE = EV.HERE
OUT = {}

# ---------------------------------------------------------------- data
v = LV.load("z0")
ok = v["ok"]
keep = [i for i, s in enumerate(v["nn3_seeds"]) if s in ("1", "2", "3")]
assert len(keep) == 3
NN = v["nn3"][keep]
DK = v["deck"]
te, _ = G.load(HERE / "data" / "test_prompt.npz", torch.device("cpu"))
G.cache(te, G.PAR.index("z0"), True)
T2 = te["t2c"].numpy().astype(np.float64)
assert T2.shape == (len(ok), 70)
assert np.allclose(10 * T2[ok, 4], v["z0_fit"][ok], atol=0.05) and np.allclose(T2[ok, 0], v["c"][ok], atol=1e-3)  # float32 cache

NAMES = ["c", "eta_fit", "phi_rel", "d0_fit", "z0_fit"] + [f"lnsig_{x}" for x in ("kappa", "phi", "d0", "z0", "tanl")]
NAMES += [f"res_{k}{i}" for i in range(1, 7) for k in ("t", "n")] + [f"hit{i}" for i in range(1, 7)] + [f"r{i}" for i in range(1, 7)] + [f"z{i}" for i in range(1, 7)]
NAMES += [f"barrel{i}" for i in range(1, 7)] + [f"lsacross{i}" for i in range(1, 7)] + [f"lsalong{i}" for i in range(1, 7)] + ["nhits"]
NAMES += [f"corr_{a}{b}" for a, b in itertools.combinations(("kappa", "phi", "d0", "z0", "tanl"), 2)] + ["lnchi2ndf"]
assert len(NAMES) == 70
UNIT = dict(c="1/GeV", eta_fit="", phi_rel="mrad", d0_fit="um", z0_fit="mm")
UNIT |= {n: "um" for n in NAMES if n.startswith("res_")} | {n: "cm" for n in NAMES if n[0] in "rz" and n[1:].isdigit()}
UNIT |= {n: "log10(um)" for n in NAMES if n.startswith("ls")}
X = T2.copy()
X[:, 2] *= 1e3
X[:, 3] *= 1e4
X[:, 4] *= 10
EXTRA = dict(pt_fit=v["pt_fit"], abs_eta_fit=np.abs(v["eta_fit"]), sig_z0=v["sig"], pull_z0=v["z0_fit"] / v["sig"], abs_z0_fit=np.abs(v["z0_fit"]),
             ln_pt_fit=np.log(v["pt_fit"]))
UNIT |= dict(pt_fit="GeV", abs_eta_fit="", sig_z0="mm", pull_z0="", abs_z0_fit="mm", ln_pt_fit="ln(GeV)")
for k, a in EXTRA.items():
    NAMES.append(k)
    X = np.c_[X, a]
NIX = {n: i for i, n in enumerate(NAMES)}
sel = np.where(ok)[0]
Xs, ep = X[sel], v["e_plain"][sel]
yN, yD = NN.mean(0)[sel], DK.mean(0)[sel]
pt_true, Y3 = v["pt"][sel], {"NN3": yN, "deck": yD}
n = len(sel)
OUT["n_tracks"] = dict(all=int(len(ok)), used=int(n))
rng = np.random.default_rng(7)
perm = rng.permutation(n)
A, B = perm[: n // 2], perm[n // 2:]
A1, A2 = A[: len(A) // 2], A[len(A) // 2:]


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))



np.savez("learn_z0_cache.npz", X=Xs, names=np.array(NAMES), ep=ep, ew=v["e_w"][sel], NN=NN[:, sel], DK=DK[:, sel], pt=pt_true, eta=v["eta_fit"][sel], z0t=v["z0_true"][sel], sel=sel)
print("saved")
