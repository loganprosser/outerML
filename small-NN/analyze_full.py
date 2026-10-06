"""Analysis for the full-acceptance global-vs-specialist study.

Reads runs_full/*/metrics.json + baselines and answers:
  1. All-5-target performance per eta band (FastFit vs global vs specialist).
  2. Single global NN vs eta-split specialists: where does splitting pay?
  3. "Something else": n_hits breakdown (3/4/5/6 hits) for the global model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline import CM_TO_UM, TARGET_COLS
from pipeline_full import bundle_from_arrays, prepare_full_arrays
from run_full_study import ARCHS, BANDS, CACHE, CSV, RUNS_DIR

UM = {  # physical-unit scale per target for readable tables
    "pca_c": 1e3,      # -> per-mille
    "pca_eta": 1.0,
    "pca_phi": 1.0,  # mrad when *1e3
    "pca_dxy": CM_TO_UM,
    "pca_dz": 1e3,    # -> mm... actually cm*10 = mm; use mm
}
UNIT_LABEL = {
    "pca_c": "1e-3", "pca_eta": "1e-3", "pca_phi": "mrad",
    "pca_dxy": "um", "pca_dz": "mm",
}
# correct scale factors
UM["pca_c"] = 1e3          # pca_c ~ 0.0005 -> 0.5 (x1e-3 units)
UM["pca_eta"] = 1e3        # -> x1e-3 units
UM["pca_phi"] = 1e3        # rad -> mrad
UM["pca_dz"] = 10.0        # cm -> mm


def load_metrics(name):
    p = RUNS_DIR / name / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def band_row(metrics, band):
    for r in metrics["band_table"]:
        if r["band"] == band:
            return r
    return None


def main():
    arrays = prepare_full_arrays(CSV, cache_path=CACHE)
    n = arrays["n_used"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    val_pool = np.sort(perm[:int(n * 0.2)])
    abs_eta_val = arrays["abs_eta"][val_pool]
    n_hits_val = arrays["n_hits"][val_pool]

    base = load_metrics("baselines")
    rows = []
    # baselines
    for method in ("fastfit", "zero"):
        for r in base[method]["band_table"]:
            rows.append({"model": method, "band": r["band"], "n": r["n"],
                         **{t: r[f"{t}_rmse"] * UM[t] for t in TARGET_COLS}})
    # models
    for loss_type, hidden in ARCHS:
        arch = "x".join(str(h) for h in hidden)
        for scope in ["global"] + list(BANDS):
            name = f"{scope}_{loss_type}_{arch}"
            m = load_metrics(name)
            if m is None:
                print(f"[missing] {name}")
                continue
            for r in m["band_table"]:
                rows.append({"model": name, "band": r["band"], "n": r["n"],
                             **{t: r[f"{t}_rmse"] * UM[t] for t in TARGET_COLS}})
    df = pd.DataFrame(rows)
    df.to_csv(RUNS_DIR / "all_targets_per_band.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== All-5-target RMSE per eta band (units: c/eta x1e-3, phi mrad, d0 um, dz mm) ===")
    for band in ["overall", "barrel", "transition", "endcap"]:
        sub = df[df.band == band].set_index("model")[TARGET_COLS]
        sub = sub.loc[[i for i in ["fastfit", "zero"] +
                       [f"global_hetero_{a}" for a in ["256x128", "256x256", "512x512x256"]] +
                       [f"{band}_hetero_{a}" for a in ["256x128", "256x256", "512x512x256"]]
                       if i in sub.index]]
        print(f"\n--- {band} ---")
        print(sub.round(3).to_string())

    # ---- global vs specialist head-to-head (hetero 256x128) ----
    print("\n=== Global vs specialist (hetero 256x128), d0 RMSE um ===")
    for band in BANDS:
        g = df[(df.model == "global_hetero_256x128") & (df.band == band)]
        s = df[(df.model == f"{band}_hetero_256x128") & (df.band == band)]
        if len(g) and len(s):
            gv, sv = g.pca_dxy.iloc[0], s.pca_dxy.iloc[0]
            print(f"{band:12s} global={gv:7.2f}  specialist={sv:7.2f}  "
                  f"delta={(sv-gv)/gv*100:+6.1f}% (neg = specialist better)")

    # ---- n_hits breakdown for the global model ----
    print("\n=== n_hits structure of the val pool ===")
    print(pd.crosstab(pd.cut(abs_eta_val, [0, 0.9, 2.2, 2.8]),
                      n_hits_val).to_string())

    # ---- reload global model, break d0 error down by band x n_hits ----
    from pipeline import (HomoTrackNet, HeteroTrackNet, predict_physical,
                          reconstruct_truth_phys)

    device = torch.device("cpu")
    for arch_name in ["256x128", "256x256", "512x512x256"]:
        run_dir = RUNS_DIR / f"global_hetero_{arch_name}"
        if not (run_dir / "final.pt").exists():
            continue
        ckpt = torch.load(run_dir / "final.pt", map_location="cpu")
        hidden = ckpt["hidden_layers"]; loss_type = ckpt["loss_type"]
        model = (HeteroTrackNet(35, hidden) if loss_type == "hetero"
                 else HomoTrackNet(35, hidden))
        model.load_state_dict(ckpt["model_state_dict"])
        # rebuild the bundle exactly as the global run saw it (train stats from train_pool)
        train_pool = np.sort(perm[int(n * 0.2):])
        bundle = bundle_from_arrays(arrays, train_pool, val_pool)
        pred, sigma = predict_physical(model, bundle, device)
        err = (pred - reconstruct_truth_phys(bundle)).numpy()
        err[:, 2] = np.arctan2(np.sin(err[:, 2]), np.cos(err[:, 2]))
        d0_um = err[:, 3] * CM_TO_UM
        rows = []
        for band, (lo, hi) in {"overall": (0.0, 4.0), **BANDS}.items():
            bm = (abs_eta_val >= lo) & (abs_eta_val < hi)
            for nh in [3, 4, 5, 6]:
                m = bm & (n_hits_val == nh)
                if m.sum() < 10:
                    continue
                rows.append({"band": band, "n_hits": nh, "n": int(m.sum()),
                             "d0_rmse_um": float(np.sqrt(np.mean(d0_um[m] ** 2))),
                             "d0_mae_um": float(np.mean(np.abs(d0_um[m])))})
        t = pd.DataFrame(rows)
        print(f"\n=== global_hetero_{arch_name}: d0 RMSE (um) by band x n_hits ===")
        print(t.pivot(index="n_hits", columns="band", values="d0_rmse_um").round(1).to_string())
        t.to_csv(run_dir / "d0_by_nhits.csv", index=False)


if __name__ == "__main__":
    main()
