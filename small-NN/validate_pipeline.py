"""Validate the self-contained pipeline against the canonical run.

Loads the canonical 512/512/256 checkpoints into the local HeteroTrackNet,
runs the val split, and compares d0 metrics to the published reference
(SD 14.76 um, MAE 7.03 um, r 0.195) and to the paired archive predictions.
"""

from pathlib import Path

import numpy as np
import torch

from pipeline import (
    CM_TO_UM, D0_INDEX, DataBundle, HeteroTrackNet, count_params,
    evaluate_d0, load_data, predict_physical, reconstruct_truth_phys,
)

HERE = Path(__file__).resolve().parent
CKPT_DIR = Path("../../SimToRecoDL/APR27PLOTS/auto_fastfit_residual/canonical/saves")
ARCHIVE = Path("../../SimToRecoDL/fastfitcompare/plots/paired_validation_predictions.npz")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = load_data(HERE / "data/filtered_particles.csv", HERE / "data/fastfit_cache.npz")
    truth = reconstruct_truth_phys(data)
    print(f"val tracks: {len(data.val_idx)}  train: {len(data.train_idx)}")

    # sanity: reconstructed truth d0 vs raw CSV truth
    import pandas as pd
    df = pd.read_csv(HERE / "data/filtered_particles.csv")
    raw_truth = df[["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]].to_numpy(dtype=np.float32)
    d0_diff = (truth[:, D0_INDEX].numpy() - raw_truth[data.val_idx, D0_INDEX]) * CM_TO_UM
    print(f"truth d0 reconstruction max |diff| = {np.abs(d0_diff).max():.3e} um (phi-independent)")

    with np.load(ARCHIVE) as arch:
        arch_nn = arch["y_nn"]
        arch_fast = arch["y_fastfit"]
        arch_true = arch["y_true"]

    for tag in ("best_val_loss", "best_overall", "final_model"):
        ck = torch.load(CKPT_DIR / f"{tag}.pt", map_location="cpu", weights_only=False)
        model = HeteroTrackNet(35, [512, 512, 256])
        model.load_state_dict(ck["model_state_dict"])
        model.to(device)
        pred, sigma = predict_physical(model, data, device)
        m = evaluate_d0(pred, truth)
        # compare to archive nn predictions (d0 col 3), raw-frame
        arch_d0 = arch_nn[:, D0_INDEX]
        mine_d0 = pred[:, D0_INDEX].numpy()
        max_diff_um = float(np.abs(mine_d0 - arch_d0).max() * CM_TO_UM)
        print(f"{tag:14s} epoch={ck['epoch']:4d} params={count_params(model):,} "
              f"SD={m['d0_sd_um']:.2f} MAE={m['d0_mae_um']:.2f} r={m['d0_r']:.3f} "
              f"max|mine-arch|={max_diff_um:.2e} um")

    # archive-published metrics recomputed here for reference
    arch_err = (arch_nn[:, D0_INDEX] - arch_true[:, D0_INDEX]) * CM_TO_UM
    fast_err = (arch_fast[:, D0_INDEX] - arch_true[:, D0_INDEX]) * CM_TO_UM
    print(f"archive NN   SD={np.std(arch_err, ddof=1):.2f} MAE={np.mean(np.abs(arch_err)):.2f} "
          f"r={np.corrcoef(arch_nn[:, D0_INDEX], arch_true[:, D0_INDEX])[0,1]:.3f}")
    print(f"archive FF   SD={np.std(fast_err, ddof=1):.2f} MAE={np.mean(np.abs(fast_err)):.2f} "
          f"r={np.corrcoef(arch_fast[:, D0_INDEX], arch_true[:, D0_INDEX])[0,1]:.3f}")


if __name__ == "__main__":
    main()
