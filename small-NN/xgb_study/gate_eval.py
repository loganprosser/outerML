"""Per-target sigma-gating: can the uncertainty head rescue the NN on
c, eta, phi, dz (where its RMSE looked bad due to rare catastrophes)?

For each target:
  - rank-correlate the NN's sigma with |error| (does sigma know?)
  - gate: flag the top-f% highest-sigma tracks, fall back to FastFit there
  - report gated NN vs XGB vs FastFit (RMSE + MAE) at several flag budgets

If the gated NN beats the current routing source for a target, the recipe
should keep the NN there (with the flag) instead of abandoning it.

Run under the codex venv: ../codex/.venv/bin/python
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from run_xgb_study import (RESULTS, load_data, make_model,
                           residuals_to_phys, wrap)

TARGETS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
UNITS = [("x1e-3", 1e3), ("x1e-3", 1e3), ("mrad", 1e3), ("um", 1e4), ("mm", 1e3)]
FLAG_FRACS = [0.001, 0.005, 0.02, 0.05]   # 0.1%, 0.5%, 2%, 5%


def main():
    d, train_idx, val = load_data()
    x, residual = d["x"], d["residual"]
    fast_raw, rot = d["fast_fit_raw"], d["rotation_angles"]
    nn_pred = d["nn_pred"]
    nn_sigma = d["nn_sigma"]
    truth = d["y_truth_raw"]

    # XGB 700x5 for the routing comparison (12 s)
    scale = residual[train_idx].std(axis=0)
    scale[scale < 1e-12] = 1.0
    preds = []
    for k in range(5):
        m = make_model(700, 5, seed=42 + k)
        m.fit(x[train_idx], residual[train_idx, k] / scale[k])
        preds.append(m.predict(x[val]) * scale[k])
    xgb_phys = residuals_to_phys(np.column_stack(preds), fast_raw, rot, val)

    nn_phys = nn_pred[val]
    fast_phys = fast_raw[val]
    truth_val = truth[val]
    sigma_val = nn_sigma[val]

    err_nn = nn_phys - truth_val
    err_nn[:, 2] = wrap(err_nn[:, 2])
    err_xgb = xgb_phys - truth_val
    err_xgb[:, 2] = wrap(err_xgb[:, 2])
    err_fast = fast_phys - truth_val
    err_fast[:, 2] = wrap(err_fast[:, 2])

    out = {}
    for t, name in enumerate(TARGETS):
        unit, k = UNITS[t]
        e_nn, e_fast, e_xgb = err_nn[:, t], err_fast[:, t], err_xgb[:, t]
        s = sigma_val[:, t]

        rho = spearmanr(s, np.abs(e_nn)).statistic
        row = {"spearman_sigma_vs_abserr": float(rho), "unit": unit,
               "fastfit": {"rmse": float(np.sqrt(np.mean(e_fast**2)) * k),
                           "mae": float(np.mean(np.abs(e_fast)) * k)},
               "xgb": {"rmse": float(np.sqrt(np.mean(e_xgb**2)) * k),
                       "mae": float(np.mean(np.abs(e_xgb)) * k)},
               "nn_ungated": {"rmse": float(np.sqrt(np.mean(e_nn**2)) * k),
                              "mae": float(np.mean(np.abs(e_nn)) * k)},
               "gated": {}}

        order = np.argsort(s)[::-1]           # highest sigma first
        for f in FLAG_FRACS:
            n_flag = max(1, int(round(f * len(val))))
            flagged = np.zeros(len(val), bool)
            flagged[order[:n_flag]] = True
            # gated NN: fall back to FastFit on flagged tracks
            e_gated = np.where(flagged, e_fast, e_nn)
            row["gated"][f"{f:.3f}"] = {
                "flag_pct": float(100 * f),
                "rmse": float(np.sqrt(np.mean(e_gated**2)) * k),
                "mae": float(np.mean(np.abs(e_gated)) * k),
            }
        out[name] = row

        print(f"\n=== {name} [{unit}]  (spearman sigma~|err| = {rho:+.3f}) ===")
        print(f"  FastFit   rmse={row['fastfit']['rmse']:9.3f}  mae={row['fastfit']['mae']:9.3f}")
        print(f"  XGB       rmse={row['xgb']['rmse']:9.3f}  mae={row['xgb']['mae']:9.3f}")
        print(f"  NN ungated rmse={row['nn_ungated']['rmse']:8.3f}  mae={row['nn_ungated']['mae']:9.3f}")
        for f in FLAG_FRACS:
            g = row["gated"][f"{f:.3f}"]
            print(f"  NN gated@{g['flag_pct']:4.2f}% rmse={g['rmse']:9.3f}  mae={g['mae']:9.3f}")

    (RESULTS / "gate_targets.json").write_text(json.dumps(out, indent=2))
    print("\n[saved] results/gate_targets.json")


if __name__ == "__main__":
    main()
