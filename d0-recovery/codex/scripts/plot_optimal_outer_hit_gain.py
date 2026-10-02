"""Compare all outer hits with the training-selected outer-hit triplet."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


CURVE_EDGES = np.arange(0.0, 201.0, 25.0)
SCATTER_EDGES = np.arange(0.0, 201.0, 50.0)
METHODS = (
    ("all outer hits", "outer_only__all_available", "#7138C7", "#4C1D95"),
    ("2 nearest + farthest (train optimum)", "outer_only__first_2_plus_farthest", "#F2388A", "#BE185D"),
)


def bin_mask(pt, low, high, final):
    return (pt >= low) & (pt <= high if final else pt < high)


def pull_value(actual, fitted):
    valid = np.isfinite(actual) & np.isfinite(fitted)
    actual, fitted = actual[valid], fitted[valid]
    sigma_actual = np.std(actual, ddof=1)
    if len(actual) < 2 or sigma_actual <= 0:
        return np.nan
    return float(np.sqrt(np.mean(((fitted - actual) / sigma_actual) ** 2)))


def style_binned_axis(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color="0.82", alpha=0.55, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    with np.load(common.RESULTS_DIR / "hit_feeding_predictions.npz") as saved:
        truth_d0 = saved["truth"][:, 3] * 1e4
        true_pt = saved["true_pt"]
        predictions = {label: saved[key][:, 3] * 1e4 for label, key, _, _ in METHODS}

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharex=True, sharey=True)
    for row, (label, _, color, _) in enumerate(METHODS):
        for column, (low, high) in enumerate(zip(SCATTER_EDGES[:-1], SCATTER_EDGES[1:])):
            selected = bin_mask(true_pt, low, high, column == len(SCATTER_EDGES) - 2)
            actual = truth_d0[selected]
            fitted = predictions[label][selected]
            valid = np.isfinite(actual) & np.isfinite(fitted)
            correlation = common.pearson(actual, fitted)
            pull = pull_value(actual, fitted)
            ax = axes[row, column]
            ax.scatter(actual[valid], fitted[valid], s=5, alpha=0.20, linewidths=0, color=color, rasterized=True)
            ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.8)
            ax.set(xlim=(-40, 40), ylim=(-80, 80))
            ax.set_title(
                f"{low:.0f}-{high:.0f} GeV, n={valid.sum():,}\n"
                f"Pearson r={correlation:.3f}   relative RMSE={pull:.2f}",
                fontsize=8.5,
            )
            if column == 0:
                ax.set_ylabel(f"{label}\ncircle-fit d0 (um)")
            if row == 1:
                ax.set_xlabel("true d0 (um)")
            ax.grid(alpha=0.15)
    fig.suptitle("Outer-only circle fit: d0 gain from optimized hit selection")
    fig.text(
        0.5, 0.01,
        "Pearson r = cov(d0 fit, d0 actual) / [sigma(d0 fit) sigma(d0 actual)]"
        "     |     relative RMSE = RMSE(fit - truth) / SD(true d0 in bin)",
        ha="center", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(common.PLOTS_DIR / "outer_only_optimal_hit_dxy_scatter_by_energy_bin.png", dpi=180)
    plt.close(fig)

    labels = [f"{low:.0f}-{high:.0f}" for low, high in zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])]
    positions = np.arange(len(labels))
    correlations = {label: [] for label, *_ in METHODS}
    pulls = {label: [] for label, *_ in METHODS}
    for label, *_ in METHODS:
        for index, (low, high) in enumerate(zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])):
            selected = bin_mask(true_pt, low, high, index == len(CURVE_EDGES) - 2)
            actual, fitted = truth_d0[selected], predictions[label][selected]
            correlations[label].append(common.pearson(actual, fitted))
            pulls[label].append(pull_value(actual, fitted))

    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.4), facecolor="white")
    for index, (label, _, color, edge) in enumerate(METHODS):
        bars = ax.bar(
            positions + (index - 0.5) * width, correlations[label], width,
            color=color, edgecolor=edge, linewidth=0.8, label=label, zorder=3,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color="#2B2135")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(positions, labels)
    ax.set(
        xlabel="true pT bin (GeV)", ylabel="Pearson r(circle-fit d0, true d0)",
        title="Outer-only d0 Pearson correlation: optimized hit-selection gain",
        ylim=(-0.15, 1.0),
    )
    style_binned_axis(ax)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_optimal_hit_dxy_pearson_by_energy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.4), facecolor="white")
    for index, (label, _, color, edge) in enumerate(METHODS):
        bars = ax.bar(
            positions + (index - 0.5) * width, pulls[label], width,
            color=color, edgecolor=edge, linewidth=0.8, label=label, zorder=3,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color="#2B2135")
    ax.set_xticks(positions, labels)
    ax.set(
        xlabel="true pT bin (GeV)", ylabel="relative RMSE",
        title="Outer-only d0 relative RMSE: optimized hit-selection gain",
    )
    style_binned_axis(ax)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.text(
        0.5, -0.16, "relative RMSE = RMSE(fit - truth) / SD(true d0 in bin)",
        transform=ax.transAxes, ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(common.PLOTS_DIR / "outer_only_optimal_hit_dxy_relative_rmse_by_energy.png", dpi=180)
    plt.close(fig)
    print("Wrote outer-only optimized-hit gain plots")


if __name__ == "__main__":
    main()
