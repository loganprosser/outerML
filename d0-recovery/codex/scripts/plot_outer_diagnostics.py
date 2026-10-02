"""Plot sequential-Kalman comparison and outer-only d0 correlation by pT."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


def weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights)
    x, y, weights = x[valid], y[valid], weights[valid]
    total = weights.sum()
    if len(x) < 3 or total <= 0:
        return np.nan
    weights = weights / total
    x_centered = x - np.sum(weights * x)
    y_centered = y - np.sum(weights * y)
    denominator = np.sqrt(np.sum(weights * x_centered**2) * np.sum(weights * y_centered**2))
    return float(np.sum(weights * x_centered * y_centered) / denominator) if denominator > 0 else np.nan


def smooth_local_correlation(pt: np.ndarray, truth: np.ndarray, prediction: np.ndarray, grid: np.ndarray, bandwidth: float) -> np.ndarray:
    return np.array(
        [weighted_pearson(truth, prediction, np.exp(-0.5 * ((pt - center) / bandwidth) ** 2)) for center in grid]
    )


def calibration_slope(truth: np.ndarray, prediction: np.ndarray) -> float:
    valid = np.isfinite(truth) & np.isfinite(prediction)
    truth, prediction = truth[valid], prediction[valid]
    variance = np.var(truth)
    return float(np.mean((truth - truth.mean()) * (prediction - prediction.mean())) / variance) if variance > 0 else np.nan


def main() -> None:
    with (common.RESULTS_DIR / "outer_only_kalman_benchmark.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row["pearson_r"]))
    names = [row["method"].replace("_", " ") for row in rows]
    values = [float(row["pearson_r"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(names, values, color=["tab:orange" if "ekf" in row["method"] else "tab:blue" for row in rows])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xlabel="Pearson r(predicted d0, true d0)", title="Outer-only: seed three hits, Kalman-update subsequent hits")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_sequential_kalman_benchmark.png", dpi=170)
    plt.close(fig)

    with (
        np.load(common.DATA_DIR / "tracks.npz") as data,
        np.load(common.DATA_DIR / "train_val_split.npz") as split,
        np.load(common.RESULTS_DIR / "outer_only_circle_method_predictions.npz") as predictions,
    ):
        validation = split["val_idx"]
        truth = predictions["truth_dxy"]
        pt = 1.0 / np.abs(data["truth"][validation, 0])
        edges = np.quantile(pt, np.linspace(0, 1, 5))
        labels, kasa, ensemble = [], [], []
        for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            selected = (pt >= low) & (pt < high if index < 3 else pt <= high)
            labels.append(f"{low:.0f}–{high:.0f}")
            kasa.append(common.pearson(truth[selected], predictions["kasa_circle"][selected]))
            ensemble.append(common.pearson(truth[selected], predictions["extra_trees_circle_ensemble"][selected]))

    positions = np.arange(4)
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    first = ax.bar(positions - width / 2, kasa, width, label="single circle", color="tab:blue")
    second = ax.bar(positions + width / 2, ensemble, width, label="circle ensemble", color="tab:red")
    ax.bar_label(first, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(second, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(positions, labels)
    ax.set(xlabel="pT bin (GeV)", ylabel="Pearson r(predicted d0, true d0)", title="Outer-only d0 recovery is strongly momentum dependent")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_dxy_correlation_vs_pt.png", dpi=170)
    plt.close(fig)

    # Same Kasa-only test for every fitted parameter. Correlation is nearly
    # saturated for four parameters; d0 is the exceptional extrapolation.
    with (
        np.load(common.RESULTS_DIR / "fit_predictions.npz") as fits,
        np.load(common.DATA_DIR / "tracks.npz") as data,
        np.load(common.DATA_DIR / "train_val_split.npz") as split,
    ):
        validation = split["val_idx"]
        truth_all = data["truth"][validation]
        fitted_all = fits["algebraic_circle__cutoff_19.4994"]
        pt = 1.0 / np.abs(truth_all[:, 0])
        edges = np.quantile(pt, np.linspace(0, 1, 5))
        correlations = {name: [] for name in common.TARGETS}
        for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            selected = (pt >= low) & (pt < high if index < 3 else pt <= high)
            for column, name in enumerate(common.TARGETS):
                correlations[name].append(common.pearson(truth_all[selected, column], fitted_all[selected, column]))
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, values in correlations.items():
        ax.plot(np.arange(4), values, marker="o", linewidth=2, label=name)
    ax.set_xticks(np.arange(4), labels)
    ax.set(xlabel="pT bin (GeV)", ylabel="Pearson r(fitted, true)", title="Outer-only Kasa fit: correlation of all five parameters")
    ax.set_ylim(0, 1.04)
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_five_parameter_correlation_vs_pt.png", dpi=170)
    plt.close(fig)

    # Continuous kernel-local correlation: no hard pT bins. Each displayed
    # point smoothly weights every track by distance in pT.
    grid = np.linspace(5.0, 195.0, 120)
    bandwidth = 15.0
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for column, name in enumerate(common.TARGETS):
        curve = smooth_local_correlation(pt, truth_all[:, column], fitted_all[:, column], grid, bandwidth)
        ax.plot(grid, curve, linewidth=2, label=name)
    ax.set(
        xlabel="true pT (GeV)",
        ylabel="Pearson correlation (fitted vs true)",
        title="Outer-only Kasa fit: Pearson correlation vs energy",
    )
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0, 1.04)
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_five_parameter_correlation_vs_pt_continuous.png", dpi=170)
    plt.close(fig)

    with np.load(common.RESULTS_DIR / "outer_only_circle_method_predictions.npz") as predictions:
        d0_truth = predictions["truth_dxy"]
        kasa_d0 = predictions["kasa_circle"]
        ensemble_d0 = predictions["extra_trees_circle_ensemble"]
    kasa_curve = smooth_local_correlation(pt, d0_truth, kasa_d0, grid, bandwidth)
    ensemble_curve = smooth_local_correlation(pt, d0_truth, ensemble_d0, grid, bandwidth)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(grid, kasa_curve, linewidth=2.2, color="tab:blue", label="Kasa circle")
    ax.plot(grid, ensemble_curve, linewidth=2.5, color="tab:red", label="circle ensemble")
    ax.set(
        xlabel="true pT (GeV)",
        ylabel="Gaussian-local Pearson r(predicted d0, true d0)",
        title=f"Outer-only d0: continuous local correlation (bandwidth {bandwidth:.0f} GeV)",
    )
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_dxy_correlation_vs_pt_continuous.png", dpi=170)
    plt.close(fig)

    # Direct prediction-versus-truth panels in the same four equal-population
    # pT ranges used by the earlier bar plot. Show both association (r) and
    # amplitude calibration (beta = cov(pred, truth) / var(truth)).
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    methods = (("Kasa circle", kasa_d0, "tab:blue"), ("circle ensemble", ensemble_d0, "tab:red"))
    for column, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        selected = (pt >= low) & (pt < high if column < 3 else pt <= high)
        for row, (method, prediction, color) in enumerate(methods):
            ax = axes[row, column]
            truth_um = d0_truth[selected] * 1e4
            prediction_um = prediction[selected] * 1e4
            correlation = common.pearson(truth_um, prediction_um)
            slope = calibration_slope(truth_um, prediction_um)
            ax.scatter(truth_um, prediction_um, s=7, alpha=0.25, color=color)
            ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.8)
            ax.axhline(0, color="0.5", linewidth=0.5)
            ax.axvline(0, color="0.5", linewidth=0.5)
            ax.set_title(f"{low:.0f}–{high:.0f} GeV, n={selected.sum()}\nr={correlation:.3f}, beta={slope:.3f}", fontsize=9)
            if column == 0:
                ax.set_ylabel(f"{method}\npredicted d0 (um)")
            if row == 1:
                ax.set_xlabel("actual d0 (um)")
            ax.set_xlim(-40, 40)
            ax.set_ylim(-80, 80)
            ax.grid(alpha=0.12)
    fig.suptitle("Outer-only d0 prediction versus actual d0 by pT bin")
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_dxy_pred_vs_actual_by_pt_bin.png", dpi=170)
    plt.close(fig)
    print("Wrote outer-only Kalman and pT diagnostic plots")


if __name__ == "__main__":
    main()
