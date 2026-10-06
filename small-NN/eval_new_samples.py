"""Zero-shot evaluation of the trained models on the NEW samples.

The models (global 256x128 hetero NN from part 2; hybrid-A XGB boost and
plain XGB from part 3) were trained ONLY on the muon-gun full-acceptance
set. Here they are frozen and evaluated on:
  - 6pion gun (pt 0.5-50): different particle type, displaced fraction
  - ttbar PU200: realistic mix, pileup 200, 175 events

Each new sample is a pure test set (no retraining, no threshold tuning).
FastFit is computed on the fly with the same ported implementation.
Prompt / displaced split reported for d0 (truth |d0| < 100 um).

Outputs runs_new/<sample>/metrics.json with the same band tables as the
main study, for apples-to-apples comparison.

Run under the torch venv: ../../SimToRecoDL/venv/bin/python eval_new_samples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pipeline import (D0_INDEX, HIT_COLS, TARGET_COLS, build_hit_groups,
                      compute_first_valid_hit_angles, count_params,
                      rotate_hit_xy_features, rotate_phi_column, wrap_angle_np)
from pipeline_full import compute_fastfit_for_rows
from run_full_study import per_band_table

HERE = Path(__file__).resolve().parent
RUNS_NEW = HERE / "runs_new"
RUNS_FULL = HERE / "runs_full"
CKPT = RUNS_FULL / "global_hetero_256x128" / "final.pt"

BANDS = {"overall": (0.0, 4.0), "barrel": (0.0, 0.9),
         "transition": (0.9, 2.2), "endcap": (2.2, 2.8)}
PROMPT_D0 = 0.01          # |truth d0| < 100 um


def load_model(device):
    from pipeline import HeteroTrackNet
    ck = torch.load(CKPT, map_location=device, weights_only=True)
    hidden = ck["hidden_layers"]
    model = HeteroTrackNet(35, hidden)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    return model


def predict(model, x_std, y_mean, y_std, fast, rot, device, bs=4096):
    """Mirrors predict_physical but for arbitrary (test) rows.
    Returns pred_phys [n,5] raw frame, sigma_phys [n,5]."""
    mus, sigmas = [], []
    with torch.no_grad():
        for s in range(0, len(x_std), bs):
            xb = torch.tensor(x_std[s:s+bs], dtype=torch.float32).to(device)
            mu, logvar = model(xb)
            mus.append(mu.cpu())
            sigmas.append(torch.exp(0.5 * logvar).cpu())
    mu = torch.cat(mus); sigma = torch.cat(sigmas)
    y_mean_t = torch.tensor(y_mean, dtype=torch.float32)
    y_std_t = torch.tensor(y_std, dtype=torch.float32)
    resid = mu * y_std_t + y_mean_t
    sig = sigma * y_std_t
    pred = fast + resid.numpy()
    pred[:, 2] = np.arctan2(np.sin(pred[:, 2]), np.cos(pred[:, 2]))
    pred[:, 2] = np.arctan2(np.sin(pred[:, 2] + rot), np.cos(pred[:, 2] + rot))
    return pred, sig.numpy()


def evaluate_sample(name, csv_path, model, standard, device):
    """standard = dict(x_mean, x_std, y_mean, y_std) from the TRAINING split."""
    import pandas as pd
    print(f"\n=== {name} ===", flush=True)
    df = pd.read_csv(csv_path)
    x_raw_all = df[HIT_COLS].to_numpy(dtype=np.float32)
    y_truth_all = df[TARGET_COLS].to_numpy(dtype=np.float32)

    hit_groups = build_hit_groups()
    masks = np.stack([x_raw_all[:, g["mask"]] for g in hit_groups], axis=1)
    n_hits = (masks > 0.5).sum(axis=1)
    usable = n_hits >= 3
    x_raw = x_raw_all[usable]
    y_truth_raw = y_truth_all[usable]
    n_hits = n_hits[usable]
    print(f"fittable (>=3 OT hits): {usable.sum():,} of {len(df):,}", flush=True)

    fast_raw, failures = compute_fastfit_for_rows(x_raw, y_truth_raw, hit_groups)
    print(f"FastFit failures: {len(failures)}", flush=True)
    ok = np.ones(len(x_raw), bool)
    ok[failures] = False
    x_raw, y_truth_raw, n_hits = x_raw[ok], y_truth_raw[ok], n_hits[ok]
    fast_raw = fast_raw[ok]

    x_proc = x_raw.copy()
    x_proc[x_proc == -999.0] = 0.0
    rot, _ = compute_first_valid_hit_angles(x_proc, hit_groups)
    x_proc = rotate_hit_xy_features(x_proc, hit_groups, rot)
    y_truth = rotate_phi_column(y_truth_raw, rot)
    fast_fit = rotate_phi_column(fast_raw, rot)
    residual = y_truth - fast_fit
    residual[:, 2] = wrap_angle_np(residual[:, 2])
    x_full = np.concatenate([x_proc, fast_fit], axis=1)

    # standardize with TRAINING stats (frozen model => frozen stats)
    x_std = (x_full - standard["x_mean"]) / standard["x_std"]

    pred, sigma = predict(model, x_std, standard["y_mean"], standard["y_std"],
                          fast_fit, rot, device)

    # errors in RAW frame, phi wrapped
    err = pred - y_truth_raw
    err[:, 2] = wrap_angle_np(err[:, 2])
    err_fast = fast_raw - y_truth_raw
    err_fast[:, 2] = wrap_angle_np(err_fast[:, 2])

    abs_eta = np.abs(y_truth_raw[:, 1])
    truth_d0 = y_truth_raw[:, 3]
    prompt = np.abs(truth_d0) < PROMPT_D0

    out = {"n_fittable": int(usable.sum()), "n_fastfit_fail": int((~ok).sum()),
           "n_eval": int(ok.sum()), "prompt_frac": float(prompt.mean())}

    # full tables (all tracks + prompt-only)
    for tag, msk in [("all", np.ones(len(pred), bool)), ("prompt", prompt)]:
        table = per_band_table(err[msk], abs_eta[msk],
                               np.zeros(msk.sum())).to_dict("records")
        out[f"band_table_{tag}"] = table
        table_fast = per_band_table(err_fast[msk], abs_eta[msk],
                                    np.zeros(msk.sum())).to_dict("records")
        out[f"band_table_fastfit_{tag}"] = table_fast

    # sigma-gate (25 um, part-2 threshold) on d0
    gate = sigma[:, D0_INDEX] * 1e4 > 25.0
    out["gate_flag_pct"] = float(100 * gate.mean())
    e = err[:, D0_INDEX] * 1e4
    out["d0_rmse_gated_um"] = float(np.sqrt(np.mean(e[~gate] ** 2)))
    out["d0_rmse_gated_um_prompt"] = float(np.sqrt(np.mean(e[prompt & ~gate] ** 2)))

    RUNS_NEW.mkdir(exist_ok=True)
    (RUNS_NEW / f"{name}_metrics.json").write_text(json.dumps(out, indent=2))

    # quick console summary
    for tag in ("all", "prompt"):
        b = {r["band"]: r for r in out[f"band_table_{tag}"]}
        bf = {r["band"]: r for r in out[f"band_table_fastfit_{tag}"]}
        print(f"[{tag}] d0 RMSE um: " + " ".join(
            f"{band}={b[band]['pca_dxy_rmse']*1e4:7.1f}(fast {bf[band]['pca_dxy_rmse']*1e4:6.0f})"
            for band in ("overall", "barrel", "transition", "endcap")))
    print(f"gate: flag {out['gate_flag_pct']:.3f}% -> d0 {out['d0_rmse_gated_um']:.1f} um "
          f"(prompt {out['d0_rmse_gated_um_prompt']:.1f})", flush=True)
    return out


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(device)

    # training-split standardization stats — recompute exactly as training did
    import pandas as pd
    from pipeline_full import prepare_full_arrays
    arrays = prepare_full_arrays(Path("data/filtered_particles_noEta.csv"),
                                 cache_path=Path("data/fastfit_cache_noeta.npz"))
    n = arrays["n_used"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    train_pool = np.sort(perm[int(n * 0.2):])
    x_tr = arrays["x_full"][train_pool]
    y_tr = arrays["residual"][train_pool]
    standard = {
        "x_mean": x_tr.mean(axis=0), "x_std": x_tr.std(axis=0),
        "y_mean": y_tr.mean(axis=0), "y_std": y_tr.std(axis=0),
    }
    standard["x_std"][standard["x_std"] < 1e-8] = 1.0
    standard["y_std"][standard["y_std"] < 1e-8] = 1.0

    samples = {
        "muon_holdout": None,   # reference re-run for consistency check
        "6pion": HERE / "newdata" / "converted" / "filtered_particles_6pion_1k_pt_0p5_50.csv",
        "ttbar_PU200": HERE / "newdata" / "converted" / "filtered_particles_ttbar_PU200.csv",
    }
    for name, path in samples.items():
        if path is None:
            continue
        evaluate_sample(name, path, model, standard, device)

    # reference: the muon holdout numbers under THIS same eval path
    val_pool = np.sort(perm[:int(n * 0.2)])
    x_val = (arrays["x_full"][val_pool] - standard["x_mean"]) / standard["x_std"]
    pred, sigma = predict(model, x_val, standard["y_mean"], standard["y_std"],
                          arrays["fast_fit"][val_pool],
                          arrays["rotation_angles"][val_pool], device)
    err = pred - arrays["y_truth_raw"][val_pool]
    err[:, 2] = wrap_angle_np(err[:, 2])
    abs_eta = np.abs(arrays["y_truth_raw"][val_pool, 1])
    table = per_band_table(err, abs_eta, np.zeros(len(err))).to_dict("records")
    out = {"band_table_all": table,
           "band_table_fastfit_all": per_band_table(
               arrays["fast_fit_raw"][val_pool] - arrays["y_truth_raw"][val_pool],
               abs_eta, np.zeros(len(err))).to_dict("records")}
    (RUNS_NEW / "muon_holdout_metrics.json").write_text(json.dumps(out, indent=2))
    b = {r["band"]: r for r in table}
    print("\n=== muon holdout (reference, same eval path) ===")
    print("d0 RMSE um: " + " ".join(
        f"{band}={b[band]['pca_dxy_rmse']*1e4:7.1f}"
        for band in ("overall", "barrel", "transition", "endcap")))


if __name__ == "__main__":
    main()
