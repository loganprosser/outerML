"""kf-nn: d0 on the displaced (wide box) holdout, where the true d0 is spread over +-2 cm: prior-free cross-check of the d0 nets (gun17 muons all have d0 ~ 0).
1 sigma of the d0 error [um] per pT bin (all |eta|) for every model; LUT trained on the wide training sample. Writes d0_hold.json"""
import json

import numpy as np

import build_nn as B
import evaluate as EV
import report as HR

H = dict(np.load("nn_wide_hold.npz"))
Tr = dict(np.load("nn_wide_train.npz"))
E = {"FastFit": HR.errs(H, H["B"][:, 0])["d0"], "official KF": HR.errs(H, H["B"][:, 2])["d0"], "improved KF": HR.errs(H, H["B"][:, 1])["d0"]}
for nm, b in (("official KF + LUT", 2), ("improved KF + LUT", 1)):
    e0 = HR.errs(Tr, Tr["B"][:, b])["d0"]
    E[nm] = HR.corrected(HR.errs(H, H["B"][:, b])["d0"], HR.lut(e0, Tr["B"][:, b], H["B"][:, b]), "d0")
for sz in EV.SIZES:
    for fam, sets in EV.FAM.items():
        m = EV.pick(f"runs_d0w/{sz}", "d0", sets)
        if m is None:
            continue
        P = EV.net_params(H, B.BASE_OF[fam[0]], np.load(m[1] + ".npz")["hold_fixed_pred"], "d0")
        E[f"{fam} NN {sz}"] = HR.errs(H, P)["d0"]
BINS = ((2, 5), (5, 10), (10, 30), (30, 65), (65, 100), (100, 135), (135, 1e9))
out = {"n_hold": int(len(H["pt"])), "d0_sd_um": float(1e4 * H["T"][:, 3].std()),
       "rows": {nm: {HR.BINS[i]: float(HR.s68(e[(H["pt"] >= lo) & (H["pt"] < hi)])) for i, (lo, hi) in enumerate(BINS)} for nm, e in E.items()}}
json.dump(out, open("d0_hold.json", "w"), indent=1)
print("| model | " + " | ".join(HR.BINS) + " |")
for nm, r in out["rows"].items():
    print(f"| {nm} | " + " | ".join(f"{v:.0f}" for v in r.values()) + " |")
