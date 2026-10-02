"""Plots for Kalman-inspired features added to robust outer-only XGBoost."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common

BASELINE = "baseline_all_triplets"
HYBRID = "all_triplets_plus_all_kalman_features"
PINK = "#F2388A"
PINK_EDGE = "#BE185D"
PURPLE = "#7C3AED"
PURPLE_EDGE = "#5420A8"
CURVE_EDGES = np.arange(0.0, 201.0, 25.0)
SCATTER_EDGES = np.arange(0.0, 201.0, 50.0)


def bin_mask(pt: np.ndarray, low: float, high: float, final: bool) -> np.ndarray:
    return (pt >= low) & (pt <= high if final else pt < high)


def pull(actual: np.ndarray, predicted: np.ndarray) -> float:
    valid = np.isfinite(actual) & np.isfinite(predicted)
    sigma = np.std(actual[valid], ddof=1)
    return float(np.sqrt(np.mean(((predicted[valid] - actual[valid]) / sigma) ** 2)))


def main() -> None:
    with np.load(common.RESULTS_DIR / "kalman_feature_xgboost_predictions.npz") as saved:
        truth = saved["truth_dxy_um"].copy()
        pt = saved["true_pt_gev"].copy()
        baseline = saved[BASELINE].copy()
        hybrid = saved[HYBRID].copy()

    # Global scatter for the new best candidate.
    valid = np.isfinite(truth) & np.isfinite(hybrid)
    correlation = common.pearson(truth, hybrid)
    fig, ax = plt.subplots(figsize=(6.6, 6.4), facecolor="white")
    ax.scatter(truth[valid], hybrid[valid], s=7, alpha=0.22, linewidths=0, color=PINK, rasterized=True)
    ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.9)
    ax.set(
        xlim=(-40, 40), ylim=(-40, 40), xlabel="true d0 (um)", ylabel="predicted d0 (um)",
    )
    ax.set_title(f"Pearson r={correlation:.3f}   relative RMSE={pull(truth, hybrid):.2f}   n={valid.sum():,}", fontsize=11)
    ax.grid(alpha=0.15)
    ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Outer-only d0 model: XGBoost + Kalman-inspired features", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(common.PLOTS_DIR / "kalman_feature_xgboost_scatter_global.png", dpi=180)
    plt.close(fig)

    # Energy-binned scatter for the new best candidate.
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.1), sharex=True, sharey=True)
    for index, (ax, low, high) in enumerate(zip(axes, SCATTER_EDGES[:-1], SCATTER_EDGES[1:])):
        selected = bin_mask(pt, low, high, index == len(SCATTER_EDGES) - 2)
        actual, predicted = truth[selected], hybrid[selected]
        finite = np.isfinite(actual) & np.isfinite(predicted)
        ax.scatter(actual[finite], predicted[finite], s=6, alpha=0.23, linewidths=0, color=PINK, rasterized=True)
        ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.8)
        ax.set(xlim=(-40, 40), ylim=(-40, 40), xlabel="true d0 (um)")
        ax.set_title(
            f"{low:.0f}-{high:.0f} GeV, n={finite.sum():,}\n"
            f"Pearson r={common.pearson(actual, predicted):.3f}   relative RMSE={pull(actual, predicted):.2f}",
            fontsize=8.8,
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("predicted d0 (um)")
    fig.suptitle("XGBoost + Kalman-inspired outer-only d0 model by true pT bin")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(common.PLOTS_DIR / "kalman_feature_xgboost_scatter_by_energy.png", dpi=180)
    plt.close(fig)

    labels = [f"{low:.0f}-{high:.0f}" for low, high in zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])]
    positions = np.arange(len(labels))
    baseline_r, hybrid_r, baseline_pull, hybrid_pull = [], [], [], []
    for index, (low, high) in enumerate(zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])):
        selected = bin_mask(pt, low, high, index == len(CURVE_EDGES) - 2)
        baseline_r.append(common.pearson(truth[selected], baseline[selected]))
        hybrid_r.append(common.pearson(truth[selected], hybrid[selected]))
        baseline_pull.append(pull(truth[selected], baseline[selected]))
        hybrid_pull.append(pull(truth[selected], hybrid[selected]))

    for baseline_values, hybrid_values, ylabel, title, filename, ylim in (
        (baseline_r, hybrid_r, "Pearson r(predicted d0, true d0)",
         "Outer-only d0 Pearson correlation by energy bin",
         "kalman_feature_xgboost_pearson_by_energy.png", (0, 1)),
        (baseline_pull, hybrid_pull, "relative RMSE", "Outer-only d0 relative RMSE by pT bin",
         "kalman_feature_xgboost_relative_rmse_by_energy.png", None),
    ):
        fig, ax = plt.subplots(figsize=(10, 5.4), facecolor="white")
        width = 0.36
        ax.bar(positions - width / 2, baseline_values, width, label="all-triplet XGBoost",
               color=PURPLE, edgecolor=PURPLE_EDGE, linewidth=0.7, zorder=3)
        ax.bar(positions + width / 2, hybrid_values, width, label="+ Kalman-inspired features",
               color=PINK, edgecolor=PINK_EDGE, linewidth=0.7, zorder=3)
        ax.set_xticks(positions, labels)
        ax.set(xlabel="true pT bin (GeV)", ylabel=ylabel, title=title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(frameon=False)
        ax.grid(axis="y", color="0.82", alpha=0.55, linewidth=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / filename, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
