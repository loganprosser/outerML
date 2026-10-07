"""Combined training: muons + new samples (6pion, ttbar_PU200).

Question: does adding the new samples to the training pool improve d0 on
(a) the muon holdout and (b) held-out slices of the new samples,
vs the muon-only model?

Design:
  - muon split identical to the main study (rng(42), 20% val): train_pool used
    for training; val_pool (muon holdout) is NEVER trained on and serves as
    the frozen reference.
  - new samples: 80/20 split each (rng(42)); train slices go into the combined
    train pool, val slices are evaluation-only.
  - three models: muon-only (baseline, re-run for fairness), muon+ttbar,
    muon+6pion+ttbar. Same 256x128 heteroscedastic recipe, EPOCHS=750.

Run: ../../SimToRecoDL/venv/bin/python newdata/train_combined.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import (HeteroTrackNet, TrainConfig, reconstruct_truth_phys,
                      resolution_vs_eta, train_model)
from pipeline_full import bundle_from_arrays, prepare_full_arrays
from run_full_study import eval_model_full, per_band_table

ROOT = Path(__file__).resolve().parent.parent
RUNS_COMBINED = ROOT / "runs_combined"
HIDDEN = (256, 128)
EPOCHS = 750
SEED = 42

wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))


def kink_flag_z(x: np.ndarray) -> np.ndarray:
    """Hits-only z-kink flag on RAW arrays (x_full: rotated hits + fastfit)."""
    masks = x[:, 4::5][:, :6] > 0.5
    r, z = x[:, 3::5][:, :6], x[:, 2::5][:, :6]
    flag = np.zeros(len(x), bool)
    for i in range(len(x)):
        m = masks[i]
        rs, zs = r[i][m], z[i][m]
        o = np.argsort(rs)
        rs, zs = rs[o], zs[o]
        if len(rs) < 4:
            continue
        h = len(rs) // 2
        zk = abs(np.polyfit(rs[-h:], zs[-h:], 1)[0]
                 - np.polyfit(rs[:h], zs[:h], 1)[0])
        flag[i] = zk > 0.02
    return flag


def evaluate_on_arrays(model, standard, arrays_dict, tag, out_dir, kinked=None):
    """Evaluate a trained model on an arbitrary eval set held in npz-like arrays.
    arrays_dict needs: x_full (raw rotated), fast_fit (rotated), residual,
    y_truth_raw (raw frame), rotation_angles."""
    import torch
    device = next(model.parameters()).device
    model.eval()
    x = (arrays_dict["x_full"] - standard["x_mean"]) / standard["x_std"]
    with torch.no_grad():
        mu, sigma = model(torch.from_numpy(x).float().to(device))
    mu = mu.cpu().numpy() * standard["y_std"] + standard["y_mean"]
    sigma = sigma.cpu().numpy() * standard["y_std"]
    sigma = np.minimum(sigma, 1e6)
    pred_rot = arrays_dict["fast_fit"] + mu          # rotated frame
    rot = arrays_dict["rotation_angles"]
    pred_raw = pred_rot.copy()
    pred_raw[:, 2] = wrap(pred_rot[:, 2] - rot)
    t = arrays_dict["y_truth_raw"]
    err = pred_raw - t
    err[:, 2] = wrap(err[:, 2])
    err_ff = arrays_dict["fast_fit_raw"] - t
    err_ff[:, 2] = wrap(err_ff[:, 2])
    eta = np.abs(t[:, 1])
    pt = 1.0 / np.abs(t[:, 0])
    prompt = np.abs(t[:, 3]) < 0.01

    res = {}
    splits = [("all", np.ones(len(t), bool))]
    if kinked is not None:
        splits.append(("clean", ~kinked))
        splits.append(("kinked", kinked))
    for split_name, sel in splits:
        if sel.sum() == 0:
            continue
        rec = {"n": int(sel.sum())}
        for meth, e in [("nn", err), ("fastfit", err_ff)]:
            d0 = np.abs(e[sel, 3]) * 1e4
            rec[meth] = {
                "d0_rmse_um": float(np.sqrt(np.mean((e[sel, 3] * 1e4) ** 2))),
                "d0_med_um": float(np.median(d0)),
                "d0_p99_um": float(np.quantile(d0, 0.99)),
                "phi_mae_mrad": float(np.mean(np.abs(e[sel, 2])) * 1e3),
                "dz_rmse_mm": float(np.sqrt(np.mean((e[sel, 4] * 10) ** 2))),
                "eta_mae": float(np.mean(np.abs(e[sel, 1]))),
                "c_mae": float(np.mean(np.abs(e[sel, 0]))),
            }
        # gate
        gate = sigma[sel, 3] * 1e4 > 25.0
        rec["nn"]["gate_flag_pct"] = float(gate.mean() * 100)
        e_d0 = err[sel, 3] * 1e4
        rec["nn"]["d0_rmse_gated_um"] = float(np.sqrt(np.mean(e_d0[~gate] ** 2)))
        res[split_name] = rec
        ff, nn = rec["fastfit"], rec["nn"]
        print(f"  [{tag} | {split_name}] n={sel.sum():6d}  "
              f"NN d0 rmse={nn['d0_rmse_um']:9.1f} med={nn['d0_med_um']:7.1f}  "
              f"gate{nn['gate_flag_pct']:5.1f}%->{nn['d0_rmse_gated_um']:9.1f}  "
              f"(fastfit med {ff['d0_med_um']:8.1f})", flush=True)
    return res


def main():
    import torch
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    RUNS_COMBINED.mkdir(exist_ok=True)

    # ---------- muon arrays + split (identical to main study) ----------
    muon = prepare_full_arrays(ROOT / "data/filtered_particles_noEta.csv",
                               cache_path=ROOT / "data/fastfit_cache_noeta.npz")
    n = muon["n_used"]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_val = int(n * 0.2)
    muon_val = np.sort(perm[:n_val])
    muon_train = np.sort(perm[n_val:])

    # ---------- new-sample arrays (already converted, FastFit computed) ----------
    def load_new(name):
        nd = np.load(ROOT / f"newdata/{name}_arrays.npz")
        arr = {k: nd[k] for k in nd.files}
        arr["x_full"] = arr.pop("x")
        # reconstruct rotated-frame fast_fit (npz stores raw + rotation angles)
        from pipeline import rotate_phi_column
        arr["fast_fit"] = rotate_phi_column(arr["fast_fit_raw"],
                                            arr["rotation_angles"])
        arr["n_used"] = len(arr["residual"])
        return arr

    pion = load_new("6pion")
    ttbar = load_new("ttbar")

    for tag, arr in [("6pion", pion), ("ttbar", ttbar)]:
        n_new = len(arr["residual"])
        r = np.random.default_rng(SEED)
        p = r.permutation(n_new)
        k = int(n_new * 0.2)
        arr["val_idx"] = np.sort(p[:k])
        arr["train_idx"] = np.sort(p[k:])

    # ---------- pools ----------
    # NOTE: indices into per-sample arrays; combined pool = concat in order
    # [muon | 6pion | ttbar]
    def cat(*parts):
        keys = ("x_full", "residual", "rotation_angles", "fast_fit")
        out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
        out["n_fastfit_failures"] = sum(p.get("n_fastfit_failures", 0)
                                        for p in parts)
        return out

    # kink flags per new sample (needed by the kink-filtered config)
    for arr in (pion, ttbar):
        arr["kinked"] = kink_flag_z(arr["x_full"])

    datasets = {
        "muon_only": {"parts": [("muon", muon, muon_train)]},
        "muon_ttbar": {"parts": [("muon", muon, muon_train),
                                 ("ttbar", ttbar, ttbar["train_idx"])]},
        "muon_pion_ttbar": {"parts": [("muon", muon, muon_train),
                                      ("pion", pion, pion["train_idx"]),
                                      ("ttbar", ttbar, ttbar["train_idx"])]},
        # kink-filtered: drop z-kinked tracks (decays-in-flight / interactions)
        # from the NEW-sample training slices; they carry meter-scale residuals
        # that dominate the NLL gradients.
        "muon_new_clean": {"parts": [
            ("muon", muon, muon_train),
            ("pion", pion, pion["train_idx"][~pion["kinked"][pion["train_idx"]]]),
            ("ttbar", ttbar, ttbar["train_idx"][~ttbar["kinked"][ttbar["train_idx"]]]),
        ]},
    }

    eval_sets = {
        "muon_holdout": (muon, muon_val, None),
        "ttbar_val": (ttbar, ttbar["val_idx"], None),
        "pion_all": (pion, np.arange(len(pion["residual"])), None),
    }

    for cfg_name, cfg in datasets.items():
        run_dir = RUNS_COMBINED / cfg_name
        out_json = run_dir / "combined_metrics.json"
        if out_json.exists():
            print(f"[skip] {cfg_name}", flush=True)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)

        # build combined arrays
        names = [p[0] for p in cfg["parts"]]
        combined = cat(*[p[1] for p in cfg["parts"]])
        # train indices: offset per part
        train_idx = []
        off = 0
        for nm, arr, tidx in cfg["parts"]:
            train_idx.append(tidx + off)
            off += len(arr["residual"])
        train_idx = np.concatenate(train_idx)

        bundle = bundle_from_arrays(combined, train_idx, muon_val)  # early-stop on muon holdout (never trained on)
        cfgT = TrainConfig(hidden_layers=HIDDEN, loss_type="hetero", epochs=EPOCHS)
        t0 = time.time()
        model, best_state, info = train_model(bundle, cfgT, device, log_every=250)
        train_seconds = time.time() - t0
        # use the BEST (early-stop) state, not the final one
        model.load_state_dict(best_state)
        model.to(device)
        final_state = best_state

        standard = {"x_mean": bundle.x_mean, "x_std": bundle.x_std,
                    "y_mean": bundle.y_mean, "y_std": bundle.y_std}
        std_np = {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v))
                  for k, v in standard.items()}
        results = {"train_seconds": train_seconds, "best_epoch": info["best_epoch"],
                   "n_train": int(len(train_idx)), "configs": {}}
        for ev_name, (arr, idx, _) in eval_sets.items():
            sub = {k: arr[k][idx] for k in ("x_full", "fast_fit", "residual",
                                            "y_truth_raw", "fast_fit_raw",
                                            "rotation_angles")}
            kinked = arr.get("kinked", None)
            kinked_sub = kinked[idx] if kinked is not None else None
            results["configs"][ev_name] = evaluate_on_arrays(
                model, standard, sub, ev_name, run_dir, kinked_sub)

        torch.save({"model_state_dict": final_state,
                    "cfg": {"hidden": HIDDEN, "loss_type": "hetero"},
                    "standard": std_np},
                   run_dir / "final.pt")
        (run_dir / "combined_metrics.json").write_text(json.dumps(results, indent=2))
        print(f"[done] {cfg_name} ({train_seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
