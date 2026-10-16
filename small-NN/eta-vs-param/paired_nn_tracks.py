"""Load the archived FastFit and canonical residual-NN paired validation rows."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "SimToRecoDL"
DATA_CSV = SOURCE / "outputCSVs" / "filtered_particles.csv"
ARCHIVE = SOURCE / "fastfitcompare" / "plots" / "paired_validation_predictions.npz"
TARGETS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
CM_TO_UM = 10_000.0


def load_paired_tracks():
    source = pd.read_csv(DATA_CSV)
    # This is the split and row order in train_fastfit_residual_auto.py.
    val_idx = np.random.default_rng(42).permutation(len(source))[:int(len(source) * 0.2)]
    with np.load(ARCHIVE) as archive:
        if archive["target_cols"].tolist() != TARGETS:
            raise ValueError("Unexpected prediction target order")
        truth = archive["y_true"]
        fastfit = archive["y_fastfit"]
        nn = archive["y_nn"]
    source_truth = source.loc[val_idx, TARGETS].to_numpy(dtype=np.float32)
    if truth.shape != source_truth.shape or not np.allclose(truth, source_truth, rtol=1e-5, atol=1e-6):
        raise ValueError("Archived prediction rows do not match the source CSV validation split")
    if fastfit.shape != truth.shape or nn.shape != truth.shape:
        raise ValueError("Prediction shapes do not match the truth rows")

    hit_columns = [f"hit_{i}_{field}" for i in range(1, 7) for field in ("x", "y", "z", "r", "mask")]
    if not set(hit_columns).issubset(source.columns):
        raise ValueError("Expected six outer hit slots in source CSV")
    for i in range(1, 7):
        occupied = source[f"hit_{i}_mask"] > 0.5
        if (source.loc[occupied, f"hit_{i}_r"] < 20.0).any():
            raise ValueError("A source hit lies inside the outer-tracker radius region")

    out = pd.DataFrame({
        "source_row": val_idx,
        "true_pt_gev": np.abs(1.0 / truth[:, 0]),
        "true_eta": truth[:, 1],
        "abs_true_eta": np.abs(truth[:, 1]),
        "true_d0_cm": truth[:, 3],
        "circle_d0_cm": fastfit[:, 3],
        "nn_d0_cm": nn[:, 3],
    })
    for method in ("circle", "nn"):
        out[f"{method}_error_um"] = (out[f"{method}_d0_cm"] - out["true_d0_cm"]) * CM_TO_UM
    if not np.isfinite(out[["true_pt_gev", "true_eta", "true_d0_cm", "circle_d0_cm", "nn_d0_cm"]]).all().all():
        raise ValueError("Nonfinite truth or prediction in paired archive")
    return out


def load_nn_uncertainty_sample():
    """Return true pT, |eta|, signed NN d0 residual, and predicted sigma in µm."""
    tracks = load_paired_tracks()
    with np.load(ARCHIVE) as saved:
        if saved["target_cols"].tolist()[3] != "pca_dxy":
            raise ValueError("Unexpected archive target order")
        if not np.array_equal(saved["y_nn"][:, 3], tracks.nn_d0_cm.to_numpy()):
            raise ValueError("Sigma archive is not aligned with the NN predictions")
        sigma = saved["y_sigma"][:, 3].astype(float) * CM_TO_UM
    if sigma.shape != (len(tracks),) or not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Missing or invalid per-track predicted d0 sigma")
    residual = (tracks.nn_d0_cm.to_numpy(dtype=float)
                - tracks.true_d0_cm.to_numpy(dtype=float)) * CM_TO_UM
    return tracks.true_pt_gev.to_numpy(), tracks.abs_true_eta.to_numpy(), residual, sigma
