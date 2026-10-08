"""Export transformer predictions for the XGBoost comparison (part 5).

Picks the BEST hetero and BEST mean-only transformer from runs_tr/ by
corrected-metric d0 RMSE, runs inference on train + val for both, and saves
xgb_study-compatible npz files (full-array row order, same keys):

  xgb_tr_data.npz        best HETERO transformer
  xgb_tr_data_mean.npz   best MEAN-ONLY transformer

Keys (both files):
  x [N,35], residual [N,5], y_truth_raw, fast_fit_raw, fast_fit (rotated),
  rotation_angles, train_idx, val_idx,
  tr_pred     [N,5]  transformer full predictions (rotated frame)
  tr_sigma    [N,5]  transformer predicted stds (physical, rotated frame)
  tr_resid    [N,5]  transformer predicted residual (pred - fastfit, phi wrapped)
  tr_run             name of the exported run

Run with torch venv AFTER run_tr_sweep.py + reeval_all.py:
  ../../SimToRecoDL/venv/bin/python export_tr_for_xgb.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import PHI_INDEX, wrap_angle_torch  # noqa: E402
from tr_common import TRConfig, build_model, load_bundle, predict_split  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs_tr"


def best_run(hetero: bool) -> str:
    """Best run by corrected d0 RMSE among hetero (or mean-only) runs."""
    best, best_rmse = None, float("inf")
    for mfile in sorted(RUNS.glob("*/metrics.json")):
        m = json.loads(mfile.read_text())
        if "config" not in m:          # e.g. two-stage run
            continue
        if bool(m["config"].get("hetero")) != hetero:
            continue
        if m["d0_rmse_um"] < best_rmse:
            best, best_rmse = m["name"], m["d0_rmse_um"]
    if best is None:
        raise SystemExit(f"no {'hetero' if hetero else 'mean-only'} run found")
    return best


def export(run_name: str, out: Path):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bundle = load_bundle()
    meta = json.loads((RUNS / run_name / "metrics.json").read_text())
    cfg = TRConfig(**meta["config"])
    model = build_model(cfg).to(device)
    ckpt = torch.load(RUNS / run_name / "state.pt", map_location=device)
    model.load_state_dict(ckpt["final_state"])
    model.eval()
    print(f"loaded {run_name}: d0rmse={meta['d0_rmse_um']:.2f} med={meta['d0_med_um']:.2f} "
          f"p99={meta['d0_p99_um']:.1f} params={meta['n_params']:,}", flush=True)

    pred_tr, sig_tr, _, _ = predict_split(model, bundle, device, "train")
    pred_va, sig_va, _, _ = predict_split(model, bundle, device, "val")

    with np.load(HERE / "tr_cache.npz") as d:
        x_full = d["x_full"]; resid = d["residual"]; fast = d["fast_fit"]
        rot = d["rotation_angles"]; y_raw = d["y_truth_raw"]; f_raw = d["fast_fit_raw"]
        tr_idx, va_idx = d["train_idx"], d["val_idx"]

    n = x_full.shape[0]
    tr_pred = np.zeros((n, 5), dtype=np.float32)
    tr_sig = np.zeros((n, 5), dtype=np.float32)
    tr_pred[tr_idx] = pred_tr.numpy()
    tr_pred[va_idx] = pred_va.numpy()
    tr_sig[tr_idx] = sig_tr.numpy()
    tr_sig[va_idx] = sig_va.numpy()

    # transformer residual in the ROTATED frame (phi wrapped).
    # tr_pred's phi was RECOVERED (un-rotated) by predict_split; re-rotate it
    # so tr_resid = pred_rot - fast_rot is purely the predicted correction and
    # fast_rot + tr_resid is the rotated-frame prediction.
    tr_pred_rot = tr_pred.copy()
    tr_pred_rot[:, PHI_INDEX] = wrap_angle_torch(
        torch.tensor(tr_pred[:, PHI_INDEX]) - torch.tensor(rot, dtype=torch.float32)
    ).numpy()
    tr_resid = tr_pred_rot - fast
    tr_resid[:, PHI_INDEX] = wrap_angle_torch(torch.tensor(tr_resid[:, PHI_INDEX])).numpy()

    np.savez_compressed(
        out,
        x=x_full.astype(np.float32),
        residual=resid.astype(np.float32),
        y_truth_raw=y_raw.astype(np.float32),
        fast_fit_raw=f_raw.astype(np.float32),
        fast_fit=fast.astype(np.float32),
        rotation_angles=rot.astype(np.float32),
        train_idx=tr_idx, val_idx=va_idx,
        tr_pred=tr_pred, tr_sigma=tr_sig, tr_resid=tr_resid.astype(np.float32),
        tr_run=run_name,
    )
    print(f"exported {out}", flush=True)


def main():
    het = best_run(hetero=True)
    mean = best_run(hetero=False)
    print(f"best hetero: {het}\nbest mean:   {mean}", flush=True)
    export(het, HERE / "xgb_tr_data.npz")
    export(mean, HERE / "xgb_tr_data_mean.npz")


if __name__ == "__main__":
    main()
