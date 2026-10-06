"""Definitive robust comparison: does hybrid A (NN + XGB boost) improve
ALL track parameters on typical tracks, immune to catastrophic outliers?

Methods compared on the shared holdout (same tracks, so errors are PAIRED):
  FastFit, NN, XGB 700x5, hybrid A 700x5, hybrid A 25x3 (deploy size)

Robust metrics per target:
  median |err|, MAE, p95 |err|, RMSE, trimmed RMSE (drop each method's own
  worst 0.5% / 1% tracks), and paired tests vs hybrid A:
  win fraction, median paired delta, Wilcoxon signed-rank p-value.

Also: the same comparison after excluding the union of all methods'
worst-1% tracks (a method-agnostic "no erroneous tracks" view), so no
method benefits from its own trimming choice.

Run under the codex venv: ../codex/.venv/bin/python
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

from run_xgb_study import load_data, make_model, residuals_to_phys, wrap

TARGETS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
UNITS = [("e-3", 1e3), ("e-3", 1e3), ("mrad", 1e3), ("um", 1e4), ("mm", 1e3)]


def train_boosters(x_tr, y_tr, x_va, n_estimators, max_depth, seed=42):
    scale = y_tr.std(axis=0)
    scale[scale < 1e-12] = 1.0
    preds = []
    for k in range(y_tr.shape[1]):
        m = make_model(n_estimators, max_depth, seed=seed + k)
        m.fit(x_tr, y_tr[:, k] / scale[k])
        preds.append(m.predict(x_va) * scale[k])
    return np.column_stack(preds)


def main():
    d, train_idx, val = load_data()
    x, residual = d["x"], d["residual"]
    fast_raw, rot = d["fast_fit_raw"], d["rotation_angles"]
    nn_resid = d["nn_resid"]
    nn_pred = d["nn_pred"]
    nn_pred_rot = d["nn_pred_rot"]
    nn_sigma = d["nn_sigma"]
    truth = d["y_truth_raw"]

    # plain XGB 700x5
    xgb_resid = train_boosters(x[train_idx], residual[train_idx], x[val], 700, 5)
    xgb_phys = residuals_to_phys(xgb_resid, fast_raw, rot, val)

    # hybrid A: boost on the NN leftover, two sizes
    x_hyb = np.concatenate([x, nn_pred_rot, nn_sigma], axis=1)
    leftover = residual - nn_resid
    preds = {}
    for tag, (n, depth) in {"hybA_700x5": (700, 5), "hybA_25x3": (25, 3)}.items():
        left = train_boosters(x_hyb[train_idx], leftover[train_idx], x_hyb[val],
                              n, depth)
        tot = nn_resid[val] + left
        tot[:, 2] = wrap(tot[:, 2])
        preds[tag] = residuals_to_phys(tot, fast_raw, rot, val)

    nn_phys = nn_pred[val]
    fast_phys = fast_raw[val]
    truth_val = truth[val]

    methods = {"FastFit": fast_phys, "NN": nn_phys, "XGB": xgb_phys, **preds}
    errs = {}
    for nm, p in methods.items():
        e = p - truth_val
        e[:, 2] = wrap(e[:, 2])
        errs[nm] = e

    n = len(val)
    print(f"n_val = {n} tracks (paired across all methods)\n")

    def trimmed_rmse(abserr, q):
        cut = np.quantile(abserr, 1 - q)
        keep = abserr <= cut
        return float(np.sqrt(np.mean(abserr[keep] ** 2)))

    verdicts = {}
    for t, name in enumerate(TARGETS):
        unit, k = UNITS[t]
        a = {nm: np.abs(errs[nm][:, t]) * k for nm in methods}
        print(f"=== {name} [{unit}] ===")
        hdr = (f"{'method':12s} {'median':>9s} {'MAE':>9s} {'p95':>9s} "
               f"{'RMSE':>9s} {'tRMSE-0.5%':>10s} {'tRMSE-1%':>9s}")
        print(hdr)
        for nm in methods:
            v = a[nm]
            print(f"{nm:12s} {np.median(v):9.4f} {np.mean(v):9.4f} "
                  f"{np.quantile(v, 0.95):9.4f} {np.sqrt(np.mean(v**2)):9.4f} "
                  f"{trimmed_rmse(v, 0.005):10.4f} {trimmed_rmse(v, 0.01):9.4f}")

        # paired tests: hybrid A (700x5) vs each other method
        hyb = np.abs(errs["hybA_700x5"][:, t])
        print(f"{'':12s} {'win%':>9s} {'med delta':>9s} {'Wilcoxon p':>10s}")
        vd = {}
        for nm in ("FastFit", "NN", "XGB"):
            o = np.abs(errs[nm][:, t])
            delta = (o - hyb) * k          # + = hybrid better
            # drop exact ties for the sign view
            nz = delta != 0
            win = 100 * (delta[nz] > 0).mean()
            med = float(np.median(delta))
            try:
                p = float(wilcoxon(o, hyb).pvalue)
            except ValueError:
                p = 1.0
            verdict = ("hybrid BETTER" if (med > 0 and p < 0.05) else
                       "hybrid WORSE" if (med < 0 and p < 0.05) else "tie")
            vd[nm] = (verdict, med, p, win)
            print(f"  hybA vs {nm:<7s} {win:8.1f}% {med:+9.4f} {p:10.2e}  -> {verdict}")
        # small hybrid vs NN only (deploy-size check)
        hyb_s = np.abs(errs["hybA_25x3"][:, t])
        delta_s = (np.abs(errs["NN"][:, t]) - hyb_s) * k
        p_s = float(wilcoxon(np.abs(errs["NN"][:, t]), hyb_s).pvalue)
        med_s = float(np.median(delta_s))
        v_s = ("hyb-small BETTER" if (med_s > 0 and p_s < 0.05) else
               "hyb-small WORSE" if (med_s < 0 and p_s < 0.05) else "tie")
        print(f"  hybA25x3 vs NN     {100*(delta_s[delta_s!=0]>0).mean():8.1f}% {med_s:+9.4f} {p_s:10.2e}  -> {v_s}")
        verdicts[name] = vd
        print()

    # union-trimmed view: exclude the worst 1% of tracks by ANY method
    print("=== union-trimmed (drop each target's worst-1% tracks by any method) ===")
    for t, name in enumerate(TARGETS):
        unit, k = UNITS[t]
        worst = np.zeros(n, bool)
        for nm in methods:
            a = np.abs(errs[nm][:, t])
            cut = np.quantile(a, 0.99)
            worst |= a > cut
        keep = ~worst
        row = []
        for nm in ("FastFit", "NN", "XGB", "hybA_700x5", "hybA_25x3"):
            v = np.abs(errs[nm][keep, t]) * k
            row.append(f"{nm}={np.sqrt(np.mean(v**2)):8.4f}")
        print(f"{name:8s} keep={keep.sum():6d}  " + "  ".join(row) + f"  [{unit} RMSE]")

    print("\n=== VERDICT (hybrid A 700x5, median + Wilcoxon) ===")
    for name, vd in verdicts.items():
        print(f"{name:8s} " + " | ".join(f"vs {nm}: {v[0]}" for nm, v in vd.items()))


if __name__ == "__main__":
    main()
