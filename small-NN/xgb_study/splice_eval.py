"""Aggressive hybrid: per-target SPLICE of XGB and NN predictions.

Motivation: on the shared holdout the NN only clearly wins d0 (and dz in the
barrel); XGB wins c, eta, phi (the NN is even WORSE than FastFit on those,
due to rare catastrophic outputs). So assemble predictions per target:

  splice variants
    c,eta,phi <- XGB ; d0,dz <- NN        ("xgb_nn")
    c,eta,phi <- XGB ; d0,dz <- hybrid A  ("xgb_hyb")
    c,eta,phi,dz <- XGB ; d0 <- NN        ("xgb_nn_dzX")
    c,eta,phi,dz <- XGB ; d0 <- hybrid A  ("xgb_hyb_dzX")

  references re-evaluated for consistency: nn, xgb700x5, hybridA700x5.

Run under the codex venv (xgboost, no torch): ../codex/.venv/bin/python.
"""

from __future__ import annotations

import json
import time

import numpy as np

from run_xgb_study import (BANDS, RESULTS, evaluate, load_data,
                           make_model, residuals_to_phys, wrap)

D0, DZ = 3, 4


def train_boosters(x_tr, y_tr, x_va, n_estimators, max_depth, seed=42):
    """One booster per target column; returns scaled-back predictions [n, k]."""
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
    nn_pred = d["nn_pred"]              # raw frame
    nn_resid = d["nn_resid"]            # rotated frame
    nn_pred_rot = d["nn_pred_rot"]
    nn_sigma = d["nn_sigma"]
    truth = d["y_truth_raw"]

    t0 = time.time()

    # --- plain XGB on the full residual (established config) ---
    xgb_resid = train_boosters(x[train_idx], residual[train_idx], x[val], 700, 5)
    print(f"[{time.time()-t0:.0f}s] plain XGB trained", flush=True)

    # --- hybrid A boost stage (leftover after the NN) ---
    x_hyb = np.concatenate([x, nn_pred_rot, nn_sigma], axis=1)
    leftover = residual - nn_resid
    hyb_left = train_boosters(x_hyb[train_idx], leftover[train_idx], x_hyb[val], 700, 5)
    hyb_resid = nn_resid[val] + hyb_left
    hyb_resid[:, 2] = wrap(hyb_resid[:, 2])
    print(f"[{time.time()-t0:.0f}s] hybrid A boost trained", flush=True)

    # --- per-target prediction arrays in the RAW frame, [n_val, 5] ---
    xgb_phys = residuals_to_phys(xgb_resid, fast_raw, rot, val)
    hyb_phys = residuals_to_phys(hyb_resid, fast_raw, rot, val)
    nn_phys = nn_pred[val]
    fast_phys = fast_raw[val]

    truth_val = truth[val]
    pools = {"xgb": xgb_phys, "nn": nn_phys, "hyb": hyb_phys, "fast": fast_phys}
    abs_eta_val = d["abs_eta"][val]
    BAND_MASKS = {"barrel": (abs_eta_val < 0.9),
                  "transition": (abs_eta_val >= 0.9) & (abs_eta_val < 2.2),
                  "endcap": (abs_eta_val >= 2.2)}

    def splice(src_map):
        """src_map: {target_idx: 'xgb'|'nn'|'hyb'|'fast'} -> assembled [n,5]."""
        out = np.empty_like(xgb_phys)
        for t in range(5):
            out[:, t] = pools[src_map.get(t, "xgb")][:, t]
        return out

    def splice_banded(per_band_map):
        """per_band_map: {band: {target_idx: pool}} -> assembled [n,5]."""
        out = np.empty_like(xgb_phys)
        for t in range(5):
            out[:, t] = pools["xgb"][:, t]
        for band, msk in BAND_MASKS.items():
            for t, pool in per_band_map[band].items():
                out[msk, t] = pools[pool][msk, t]
        return out

    C, ETA, PHI = 0, 1, 2
    variants = {
        "xgb_nn":       {D0: "nn", DZ: "nn"},
        "xgb_hyb":      {D0: "hyb", DZ: "hyb"},
        "xgb_nn_dzX":   {D0: "nn"},
        "xgb_hyb_dzX":  {D0: "hyb"},
        # simple deployment recipe: correct what the correctors win,
        # pass through what FastFit already does best
        "recipe":       {C: "xgb", ETA: "fast", PHI: "xgb", D0: "hyb", DZ: "fast"},
    }

    # oracle: per (band, target) pick whichever pool has the lowest RMSE
    def oracle_map():
        names = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
        per_band = {}
        print("[oracle] best source per band x target (by RMSE):")
        for band, msk in {"overall": np.ones(len(val), bool), **BAND_MASKS}.items():
            sel = {}
            for t, nm in enumerate(names):
                best, best_r = None, np.inf
                for pn, pool in pools.items():
                    r = np.sqrt(np.mean((pool[msk, t] - truth_val[msk, t]) ** 2))
                    if t == PHI:
                        e = pool[msk, t] - truth_val[msk, t]
                        r = np.sqrt(np.mean(wrap(e) ** 2))
                    if r < best_r:
                        best, best_r = pn, r
                sel[t] = best
            if band != "overall":
                per_band[band] = sel
            print(f"  {band:11s} " + "  ".join(f"{nm.split('_')[1]}={sel[i]}" for i, nm in enumerate(names)))
        return per_band

    variants["oracle"] = None  # placeholder, replaced below
    oracle_per_band = oracle_map()

    out = {}
    for name, pred in [("xgb700x5", xgb_phys), ("nn", nn_phys),
                       ("hybridA700x5", hyb_phys), ("fastfit", fast_phys)]:
        err, band_table = evaluate(pred, truth, fast_raw, rot, val,
                                   d["abs_eta"], d["pt_gev"])
        out[name] = band_table
        print(f"[done] {name}", flush=True)
    for name, src_map in variants.items():
        pred = splice_banded(oracle_per_band) if name == "oracle" else splice(src_map)
        err, band_table = evaluate(pred, truth, fast_raw, rot, val,
                                   d["abs_eta"], d["pt_gev"])
        out[name] = band_table
        print(f"[done] {name}", flush=True)

    (RESULTS / "splice.json").write_text(json.dumps(out, indent=2))
    print(f"[saved] results/splice.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
