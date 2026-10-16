"""Plot the archived outer-hit FastFit and canonical residual NN on paired tracks.

Source: ../SimToRecoDL/fastfitcompare/plots/paired_validation_predictions.npz.
Both predictions in that archive were evaluated on the same validation rows
and use only the six outer-tracker hit slots in filtered_particles.csv.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_d0_resolution_vs_eta import (
    CM_TO_UM, ETA_EDGES, PT_EDGES, plot, plot_bias, summarize,
)


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "SimToRecoDL"
DATA_CSV = SOURCE / "outputCSVs" / "filtered_particles.csv"
ARCHIVE = SOURCE / "fastfitcompare" / "plots" / "paired_validation_predictions.npz"
TARGETS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
OUTER_ETA_EDGES = np.arange(0.0, 0.901, 0.1)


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

    # The source CSV has six outer hit slots and no pixel columns. Check that
    # its occupied hits lie outside the pixel region before describing it so.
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


def plot_combined(summary, pt_edges, output):
    """Overlay every pT interval in one axes; color encodes pT, style method."""
    n_ranges = len(pt_edges) - 1
    cmap = plt.get_cmap("turbo", n_ranges)
    colors = [cmap(i) for i in range(n_ranges)]
    fig, ax = plt.subplots(figsize=(12, 7.5), layout="constrained")
    for i, (lo, hi) in enumerate(zip(pt_edges[:-1], pt_edges[1:])):
        for method, linestyle, marker in (("circle", "-", "o"), ("nn", "--", "s")):
            data = summary[
                (summary.pt_low_gev == lo)
                & (summary.pt_high_gev == hi)
                & (summary.method == method)
                & summary.resolution_um.notna()
            ]
            if data.empty:
                continue
            y = data.resolution_um.to_numpy()
            yerr = np.vstack([
                y - data.resolution_lo_um.to_numpy(),
                data.resolution_hi_um.to_numpy() - y,
            ])
            ax.errorbar(
                data.eta_center, y, yerr=yerr, color=colors[i],
                linestyle=linestyle, marker=marker, markersize=3,
                linewidth=1.2, capsize=1.8, alpha=0.9,
            )
    ax.set_yscale("log")
    ax.set_xlim(0, 0.9)
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(r"$d_0$ residual SD [$\mu$m]")
    ax.set_title("Outer tracker: FastFit circle and residual NN by true pT")
    ax.grid(True, which="both", alpha=0.25)
    method_handles = [
        Line2D([0], [0], color="0.25", linestyle="-", marker="o", label="Circle fit"),
        Line2D([0], [0], color="0.25", linestyle="--", marker="s", label="Residual NN"),
    ]
    method_legend = ax.legend(handles=method_handles, loc="upper left", title="Method")
    ax.add_artist(method_legend)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(n_ranges + 1), n_ranges)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(mappable, ax=ax, ticks=np.arange(n_ranges) + 0.5, pad=0.02)
    colorbar.ax.set_yticklabels([f"{lo:g}–{hi:g}" for lo, hi in zip(pt_edges[:-1], pt_edges[1:])])
    colorbar.set_label(r"True $p_T$ range [GeV]")
    fig.savefig(output, dpi=190)
    plt.close(fig)


def main():
    results = HERE / "results"
    plots = HERE / "plots"
    results.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    tracks = load_paired_tracks()
    tracks.to_csv(results / "outer_only_paired_d0_tracks.csv", index=False)
    summary = summarize(tracks, PT_EDGES, OUTER_ETA_EDGES, min_tracks=20, n_boot=1000, seed=42)
    summary = summary[summary.method.isin(("circle", "nn"))].copy()
    summary.to_csv(results / "outer_only_d0_resolution_vs_eta.csv", index=False)
    plot(summary, None, PT_EDGES, plots / "outer_only_d0_resolution_vs_eta.png",
         title=r"Outer tracker simhits: FastFit circle vs residual NN, $d_0^{\rm pred}-d_0^{\rm true}$",
         nn_label="Residual NN")
    plot_bias(summary, PT_EDGES, plots / "outer_only_d0_bias_vs_eta.png",
              title=r"Outer tracker simhits: FastFit circle vs residual NN, signed $d_0$ bias",
              nn_label="Residual NN")
    plot_combined(summary, PT_EDGES, plots / "outer_only_d0_resolution_vs_eta_combined.png")
    print(f"Saved {len(tracks)} paired outer-only tracks and {len(summary)} bin/method rows")
    print(tracks[["circle_error_um", "nn_error_um"]].agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
