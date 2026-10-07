"""Zero-shot eval on new samples with clean/kinked split.

Splits tracks into 'clean' (smooth trajectory; the population the fast
linearized fit was designed for) vs 'kinked' (decays-in-flight / hadronic
interactions), using hits only — no truth. Reuses the eval_new_samples
pipeline for predictions, then reports d0 metrics per split.

Run with torch venv:  ../../SimToRecoDL/venv/bin/python newdata/clean_split_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from pipeline import (D0_INDEX, HIT_COLS, TARGET_COLS, build_hit_groups,
                      compute_first_valid_hit_angles, rotate_hit_xy_features,
                      rotate_phi_column, wrap_angle_np)
from pipeline_full import compute_fastfit_for_rows
from eval_new_samples import load_model, predict

ROOT = Path(__file__).resolve().parent.parent
RUNS_NEW = ROOT / "runs_new"
PROMPT_D0 = 0.01  # |truth d0| < 100 um


def kink_flags(x_raw: np.ndarray, hit_groups) -> np.ndarray:
    """Hits-only kink flag on the RAW (unrotated) hit coordinates."""
    masks = np.stack([x_raw[:, g["mask"]] for g in hit_groups], axis=1) > 0.5
    r = np.stack([x_raw[:, g["r"]] for g in hit_groups], axis=1)
    z = np.stack([x_raw[:, g["z"]] for g in hit_groups], axis=1)
    ph = np.arctan2(np.stack([x_raw[:, g["y"]] for g in hit_groups], axis=1),
                    np.stack([x_raw[:, g["x"]] for g in hit_groups], axis=1))
    kinked = np.zeros(len(x_raw), dtype=bool)
    for i in range(len(x_raw)):
        m = masks[i]
        rs, zs, ps = r[i][m], z[i][m], ph[i][m]
        o = np.argsort(rs)
        rs, zs, ps = rs[o], zs[o], ps[o]
        if len(rs) < 4:
            continue
        h = len(rs) // 2
        zk = abs(np.polyfit(rs[-h:], zs[-h:], 1)[0]
                 - np.polyfit(rs[:h], zs[:h], 1)[0])
        pk = abs(np.mean(np.diff(ps[h:])) - np.mean(np.diff(ps[:h + 1])))
        kinked[i] = (zk > 0.02) or (pk > 0.005)
    return kinked


def d0_metrics(err_cm, gate):
    e = err_cm * 1e4
    return {
        "rmse_um": float(np.sqrt(np.mean(e ** 2))),
        "med_um": float(np.median(np.abs(e))),
        "p99_um": float(np.quantile(np.abs(e), 0.99)),
        "gate_flag_pct": float(gate.mean() * 100),
        "gate_kept_rmse_um": float(np.sqrt(np.mean(e[~gate] ** 2))) if (~gate).any() else None,
        "gate_flagged_med_um": float(np.median(np.abs(e[gate]))) if gate.any() else None,
    }


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(device)

    # training-split standardization (identical to eval_new_samples)
    from pipeline_full import prepare_full_arrays
    arrays = prepare_full_arrays(Path("data/filtered_particles_noEta.csv"),
                                 cache_path=Path("data/fastfit_cache_noeta.npz"))
    n = arrays["n_used"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    train_pool = np.sort(perm[int(n * 0.2):])
    x_tr = arrays["x_full"][train_pool]
    y_tr = arrays["residual"][train_pool]
    standard = {"x_mean": x_tr.mean(axis=0), "x_std": x_tr.std(axis=0),
                "y_mean": y_tr.mean(axis=0), "y_std": y_tr.std(axis=0)}
    standard["x_std"][standard["x_std"] < 1e-8] = 1.0
    standard["y_std"][standard["y_std"] < 1e-8] = 1.0

    samples = {
        "6pion": ROOT / "newdata" / "converted" / "filtered_particles_6pion_1k_pt_0p5_50.csv",
        "ttbar_PU200": ROOT / "newdata" / "converted" / "filtered_particles_ttbar_PU200.csv",
    }
    for name, csv_path in samples.items():
        df = pd.read_csv(csv_path)
        x_raw_all = df[HIT_COLS].to_numpy(dtype=np.float32)
        y_truth_all = df[TARGET_COLS].to_numpy(dtype=np.float32)
        hit_groups = build_hit_groups()
        masks = np.stack([x_raw_all[:, g["mask"]] for g in hit_groups], axis=1)
        usable = (masks > 0.5).sum(axis=1) >= 3
        x_raw = x_raw_all[usable]
        y_truth_raw = y_truth_all[usable]
        fast_raw, failures = compute_fastfit_for_rows(x_raw, y_truth_raw, hit_groups)
        ok = np.ones(len(x_raw), bool)
        ok[failures] = False
        x_raw, y_truth_raw, fast_raw = x_raw[ok], y_truth_raw[ok], fast_raw[ok]

        kinked = kink_flags(x_raw, hit_groups)
        prompt = np.abs(y_truth_raw[:, 3]) < PROMPT_D0

        x_proc = x_raw.copy()
        x_proc[x_proc == -999.0] = 0.0
        rot, _ = compute_first_valid_hit_angles(x_proc, hit_groups)
        x_proc = rotate_hit_xy_features(x_proc, hit_groups, rot)
        fast_fit = rotate_phi_column(fast_raw, rot)
        x_full = np.concatenate([x_proc, fast_fit], axis=1)
        x_std = (x_full - standard["x_mean"]) / standard["x_std"]
        pred, sigma = predict(model, x_std, standard["y_mean"], standard["y_std"],
                              fast_fit, rot, device)

        err_nn = pred - y_truth_raw
        err_nn[:, 2] = wrap_angle_np(err_nn[:, 2])
        err_ff = fast_raw - y_truth_raw
        err_ff[:, 2] = wrap_angle_np(err_ff[:, 2])

        out = {"n_eval": int(len(x_raw)), "n_kinked": int(kinked.sum()),
               "n_prompt": int(prompt.sum())}
        print(f"\n##### {name}: n={len(x_raw)} kinked={kinked.sum()} "
              f"({100*kinked.mean():.1f}%) #####", flush=True)
        for split_name, sel in [("all", np.ones(len(x_raw), bool)),
                                ("clean", ~kinked),
                                ("kinked", kinked),
                                ("clean_prompt", ~kinked & prompt),
                                ("kinked_prompt", kinked & prompt)]:
            if sel.sum() == 0:
                continue
            gate = sigma[sel, D0_INDEX] * 1e4 > 25.0
            rec = {"n": int(sel.sum())}
            rec["fastfit"] = d0_metrics(err_ff[sel, D0_INDEX], gate)
            rec["nn"] = d0_metrics(err_nn[sel, D0_INDEX], gate)
            out[split_name] = rec
            ff, nn = rec["fastfit"], rec["nn"]
            print(f"  [{split_name:13s}] n={sel.sum():6d}  "
                  f"fastfit RMSE={ff['rmse_um']:10.1f} (med {ff['med_um']:8.1f})  "
                  f"NN RMSE={nn['rmse_um']:9.1f} (med {nn['med_um']:7.1f})  "
                  f"gate {nn['gate_flag_pct']:5.1f}% keptRMSE={nn['gate_kept_rmse_um'] if nn['gate_kept_rmse_um'] else -1:9.1f}")

        # correlation of NN prediction with true residual on clean vs kinked
        residual = rotate_phi_column(y_truth_raw, rot) - fast_fit
        residual[:, 2] = wrap_angle_np(residual[:, 2])
        mu_rot = rotate_phi_column(pred, rot) - fast_fit  # NN residual pred in rotated frame
        for split_name, sel in [("clean", ~kinked), ("kinked", kinked)]:
            c = np.corrcoef(mu_rot[sel, D0_INDEX], residual[sel, D0_INDEX])[0, 1]
            out[f"corr_{split_name}"] = float(c)
            print(f"  corr(NN resid, true resid) [{split_name}] = {c:.3f}")

        np.save(ROOT / "newdata" / f"{name}_kinkflag.npy", kinked)
        (RUNS_NEW / f"{name}_clean_split.json").write_text(json.dumps(out, indent=2))
        print(f"saved -> runs_new/{name}_clean_split.json", flush=True)


if __name__ == "__main__":
    main()
