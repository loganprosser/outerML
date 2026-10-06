"""Per-model shrinkage analysis: d0 regression slope and predicted-vs-true SD.

For each run's final state: slope of predicted d0 regressed on true d0
(1.0 = perfect unbiased correction, 0 = collapse to constant/zero predictor),
plus SD of predictions vs SD of truth. This separates genuine correction
from shrinkage on the prompt sample (true d0 spread ~9um).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pipeline import (
    CM_TO_UM, D0_INDEX, HeteroTrackNet, HomoTrackNet, load_data,
    reconstruct_truth_phys,
)

HERE = Path(__file__).resolve().parent
RUNS_DIRS = [HERE / "runs", HERE / "runs_seeds"]
OUT = HERE / "results"


def load_model(run_dir: Path):
    ck = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)
    cls = HeteroTrackNet if ck["loss_type"] == "hetero" else HomoTrackNet
    model = cls(35, ck["hidden_layers"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def main():
    data = load_data(HERE / "data/filtered_particles.csv", HERE / "data/fastfit_cache.npz")
    truth = reconstruct_truth_phys(data)
    true_d0 = truth[:, D0_INDEX].numpy() * CM_TO_UM
    y_std_t = torch.tensor(data.y_std)
    y_mean_t = torch.tensor(data.y_mean)

    rows = {}
    for runs_dir in RUNS_DIRS:
        if not runs_dir.exists():
            continue
        for run_dir in sorted(runs_dir.glob("*")):
            if not (run_dir / "final.pt").exists():
                continue
            model = load_model(run_dir)
            preds = []
            with torch.no_grad():
                for s in range(0, data.x_val.shape[0], 4096):
                    out = model(data.x_val[s:s + 4096])
                    preds.append(out[0] if isinstance(out, tuple) else out)
            mu = torch.cat(preds)
            resid = mu * y_std_t + y_mean_t
            pred_d0 = (data.fast_val[:, D0_INDEX] + resid[:, D0_INDEX]).numpy() * CM_TO_UM
            slope = float(np.polyfit(true_d0, pred_d0, 1)[0])
            r = float(np.corrcoef(pred_d0, true_d0)[0, 1])
            rows[run_dir.name] = {
                "d0_slope": slope,
                "d0_r": r,
                "pred_sd_um": float(np.std(pred_d0, ddof=1)),
                "true_sd_um": float(np.std(true_d0, ddof=1)),
                "resid_sd_um": float(np.std(pred_d0 - true_d0, ddof=1)),
            }
    OUT.mkdir(exist_ok=True)
    (OUT / "shrinkage.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for name, row in rows.items():
        print(f"{name:26s} slope={row['d0_slope']:6.3f} r={row['d0_r']:6.3f} "
              f"residSD={row['resid_sd_um']:6.2f}um", flush=True)
    print("shrinkage analysis written", flush=True)


if __name__ == "__main__":
    main()
