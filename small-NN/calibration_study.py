"""Calibration analysis for heteroscedastic models across sizes.

For each hetero run: predicted d0 sigma scale (RMS of predicted sigma),
observed RMSE, ratio (observed MSE / mean predicted variance), and the
fraction of tracks within +-1 sigma and +-2 sigma. Mirrors the
eta-vs-param calibration methodology.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pipeline import (
    CM_TO_UM, D0_INDEX, HeteroTrackNet, count_params, load_data,
    predict_physical, reconstruct_truth_phys,
)

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
OUT = HERE / "results"


def analyze(run_dir: Path):
    ck = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)
    hidden = ck["hidden_layers"]
    model = HeteroTrackNet(35, hidden)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def main():
    data = load_data(HERE / "data/filtered_particles.csv", HERE / "data/fastfit_cache.npz")
    truth = reconstruct_truth_phys(data)

    rows = {}
    for run_dir in sorted(RUNS_DIR.glob("hetero_*")):
        if not (run_dir / "final.pt").exists():
            continue
        model = analyze(run_dir)
        pred, sigma = predict_physical(model, data, "cpu")
        err = (pred[:, D0_INDEX] - truth[:, D0_INDEX]).numpy() * CM_TO_UM
        sig = sigma[:, D0_INDEX].numpy() * CM_TO_UM
        mse = float(np.mean(err ** 2))
        mean_var = float(np.mean(sig ** 2))
        cov1 = float(np.mean(np.abs(err) <= sig))
        cov2 = float(np.mean(np.abs(err) <= 2 * sig))
        rows[run_dir.name] = {
            "n_params": count_params(model),
            "rmse_um": float(np.sqrt(mse)),
            "predicted_sigma_rms_um": float(np.sqrt(mean_var)),
            "mse_over_predvar": mse / mean_var,
            "coverage_1sigma": cov1,
            "coverage_2sigma": cov2,
        }
        print(f"{run_dir.name:22s} params={rows[run_dir.name]['n_params']:>8,} "
              f"RMSE={rows[run_dir.name]['rmse_um']:6.2f}um "
              f"predRMS={rows[run_dir.name]['predicted_sigma_rms_um']:6.2f}um "
              f"cov1s={cov1:.3f} cov2s={cov2:.3f}", flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("calibration analysis written", flush=True)


if __name__ == "__main__":
    main()
