"""kf-nn: d0 nets trained on three samples (prior of the true d0 in the training data) -> d0 1 sigma [um] on gun17 (prompt, true d0 ~ 0) and the slope of the estimate vs the true d0 on the net's own holdout.
runs_d0leak: prompt muons (true d0 within +-20 um), runs_d0: displaced box +-1.4 mm (d0 sd 0.81 mm), runs_d0w: displaced box +-1.4 cm (d0 sd 8.1 mm). Writes ablation_d0.json"""
import json
import os

import numpy as np

import build_nn as B
import evaluate as EV
import report as HR

RUNS = {"prompt muons (d0 ~ 0)": ("runs_d0leak", "nn_promptd0_hold.npz"), "displaced box +-1.4 mm": ("runs_d0", "nn_disp_hold.npz"), "displaced box +-1.4 cm": ("runs_d0w", "nn_wide_hold.npz")}
out = {}
for name, (rd, hold) in RUNS.items():
    if not os.path.isdir(rd):
        continue
    os.environ["KFNN_D0"] = rd
    os.environ["KFNN_TRD"] = "nn_disp_train.npz"
    D, E, info = EV.models("g17", "free")
    H = dict(np.load(hold))
    out[name] = {}
    for sz in EV.SIZES:
        for fam, sets in (("a", EV.SETS_A), ("b", ("b_cov",)), ("c", ("c_cov_res",))):
            m = EV.pick(f"{rd}/{sz}", "d0", sets)
            if m is None:
                continue
            nm = f"{fam} NN {sz}"
            row = {b: float(HR.s68(E[nm]["d0"][(D["pt"] >= lo) & (D["pt"] < hi)])) for b, (lo, hi) in (("2-5", (2, 5)), ("30-65", (30, 65)), (">=135", (135, 1e9)))}
            pred = np.load(m[1] + ".npz")["hold_fixed_pred"]
            P = EV.net_params(H, B.BASE_OF[fam[0]], pred, "d0")
            sl = {}
            for b, (lo, hi) in (("2-5", (2, 5)), ("30-65", (30, 65)), (">=135", (135, 1e9))):
                k = (H["pt"] >= lo) & (H["pt"] < hi)
                sl[b] = float(np.polyfit(1e4 * H["T"][k, 3], 1e4 * P[k, 3], 1)[0]) if H["T"][k, 3].std() > 100e-4 else None
            out[name][nm] = dict(gun17_d0_sigma_um=row, own_holdout_slope=sl, hold_nll=m[0]["best_hold_nll"])
json.dump(out, open("ablation_d0.json", "w"), indent=1)
print(json.dumps(out, indent=1))
