"""Circle-fit-only d0 scatter, Pearson, and relative RMSE versus true pT."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


CURVE_EDGES_GEV = np.arange(0.0, 201.0, 25.0)
SCATTER_EDGES_GEV = np.arange(0.0, 201.0, 50.0)
VIEWS = (
    ("full detector", "algebraic_circle__cutoff_0.0000", "tab:blue"),
    ("outer only", "algebraic_circle__cutoff_19.4994", "tab:orange"),
)
BAR_COLORS = {"full detector": "#7138C7", "outer only": "#F2388A"}
BAR_EDGES = {"full detector": "#4C1D95", "outer only": "#BE185D"}
GAUSSIAN_WIDTH_GEV = 15.0


def bin_mask(pt: np.ndarray, low: float, high: float, final: bool) -> np.ndarray:
    return (pt >= low) & (pt <= high if final else pt < high)


def pull_summary(actual: np.ndarray, fitted: np.ndarray) -> float:
    """RMSE divided by the bin's population SD of true d0."""
    valid = np.isfinite(actual) & np.isfinite(fitted)
    actual, fitted = actual[valid], fitted[valid]
    sigma_actual = np.std(actual, ddof=1)
    if len(actual) < 2 or sigma_actual <= 0:
        return np.nan
    pulls = (fitted - actual) / sigma_actual
    return float(np.sqrt(np.mean(pulls**2)))


def weighted_pearson(actual: np.ndarray, fitted: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(actual) & np.isfinite(fitted) & np.isfinite(weights)
    actual, fitted, weights = actual[valid], fitted[valid], weights[valid]
    total = weights.sum()
    if len(actual) < 3 or total <= 0:
        return np.nan
    weights = weights / total
    actual_centered = actual - np.sum(weights * actual)
    fitted_centered = fitted - np.sum(weights * fitted)
    denominator = np.sqrt(
        np.sum(weights * actual_centered**2) * np.sum(weights * fitted_centered**2)
    )
    return float(np.sum(weights * actual_centered * fitted_centered) / denominator) if denominator > 0 else np.nan


def weighted_pull(actual: np.ndarray, fitted: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(actual) & np.isfinite(fitted) & np.isfinite(weights)
    actual, fitted, weights = actual[valid], fitted[valid], weights[valid]
    total = weights.sum()
    if len(actual) < 2 or total <= 0:
        return np.nan
    weights = weights / total
    actual_mean = np.sum(weights * actual)
    sigma_actual = np.sqrt(np.sum(weights * (actual - actual_mean) ** 2))
    if sigma_actual <= 0:
        return np.nan
    return float(np.sqrt(np.sum(weights * ((fitted - actual) / sigma_actual) ** 2)))


def main() -> None:
    with np.load(common.RESULTS_DIR / "fit_predictions.npz") as saved:
        truth = saved["truth"].copy()
        predictions = {label: saved[key].copy() for label, key, _ in VIEWS}

    true_d0_um = truth[:, 3] * 1e4
    true_pt_gev = 1.0 / np.abs(truth[:, 0])

    # Scatter panels use four wider physical bins to keep individual tracks
    # visible. The two rows make the outer-only degradation explicit.
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharex=True, sharey=True)
    for row, (label, _, color) in enumerate(VIEWS):
        fitted_all = predictions[label][:, 3] * 1e4
        for column, (low, high) in enumerate(zip(SCATTER_EDGES_GEV[:-1], SCATTER_EDGES_GEV[1:])):
            selected = bin_mask(true_pt_gev, low, high, column == len(SCATTER_EDGES_GEV) - 2)
            actual = true_d0_um[selected]
            fitted = fitted_all[selected]
            valid = np.isfinite(actual) & np.isfinite(fitted)
            correlation = common.pearson(actual, fitted)
            pull = pull_summary(actual, fitted)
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
    fig.suptitle("Circle-fit d0 correlation by true pT bin")
    fig.text(
        0.5, 0.01,
        "Pearson r = cov(d0 fit, d0 actual) / [sigma(d0 fit) sigma(d0 actual)]"
        "     |     relative RMSE = RMSE(fit - truth) / SD(true d0 in bin)",
        ha="center", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_scatter_by_energy_bin.png", dpi=180)
    plt.close(fig)

    bin_labels = [
        f"{low:.0f}-{high:.0f}"
        for low, high in zip(CURVE_EDGES_GEV[:-1], CURVE_EDGES_GEV[1:])
    ]
    correlations = {}
    pulls = {}
    counts = {}
    for label, _, _ in VIEWS:
        fitted_all = predictions[label][:, 3] * 1e4
        correlations[label], pulls[label], counts[label] = [], [], []
        for index, (low, high) in enumerate(zip(CURVE_EDGES_GEV[:-1], CURVE_EDGES_GEV[1:])):
            selected = bin_mask(true_pt_gev, low, high, index == len(CURVE_EDGES_GEV) - 2)
            actual = true_d0_um[selected]
            fitted = fitted_all[selected]
            valid = np.isfinite(actual) & np.isfinite(fitted)
            correlations[label].append(common.pearson(actual, fitted))
            pulls[label].append(pull_summary(actual, fitted))
            counts[label].append(int(valid.sum()))

    positions = np.arange(len(bin_labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.4), facecolor="white")
    ax.set_facecolor("white")
    for view_index, (label, _, _) in enumerate(VIEWS):
        offset = (view_index - 0.5) * width
        bars = ax.bar(
            positions + offset, correlations[label], width,
            color=BAR_COLORS[label], edgecolor=BAR_EDGES[label], linewidth=0.8,
            label=label, zorder=3,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color="#2B2135")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(positions, bin_labels)
    ax.set(
        xlabel="true pT bin (GeV)",
        ylabel="Pearson r(circle-fit d0, true d0)",
        title="Circle-fit d0 Pearson correlation by energy bin",
        ylim=(-0.15, 1.0),
    )
    ax.title.set_fontweight("normal")
    ax.grid(axis="y", color="0.82", alpha=0.55, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_pearson_vs_energy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.4), facecolor="white")
    ax.set_facecolor("white")
    for view_index, (label, _, _) in enumerate(VIEWS):
        offset = (view_index - 0.5) * width
        bars = ax.bar(
            positions + offset, pulls[label], width,
            color=BAR_COLORS[label], edgecolor=BAR_EDGES[label], linewidth=0.8,
            label=label, zorder=3,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color="#2B2135")
    ax.set_xticks(positions, bin_labels)
    ax.set(
        xlabel="true pT bin (GeV)",
        ylabel="relative RMSE",
        title="Circle-fit d0 relative RMSE by pT bin",
    )
    ax.text(
        0.5, -0.16,
        "relative RMSE = RMSE(fit - truth) / SD(true d0 in bin)",
        transform=ax.transAxes, ha="center", fontsize=9,
    )
    ax.title.set_fontweight("normal")
    ax.grid(axis="y", color="0.82", alpha=0.55, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_relative_rmse_vs_energy.png", dpi=180)
    plt.close(fig)

    # Continuous local curves. At each grid point, every track contributes
    # with a Gaussian weight based on its pT distance from that point.
    grid_gev = np.linspace(5.0, 195.0, 191)
    smooth_correlations = {}
    smooth_pulls = {}
    for label, _, _ in VIEWS:
        fitted = predictions[label][:, 3] * 1e4
        smooth_correlations[label] = []
        smooth_pulls[label] = []
        for center in grid_gev:
            weights = np.exp(-0.5 * ((true_pt_gev - center) / GAUSSIAN_WIDTH_GEV) ** 2)
            smooth_correlations[label].append(weighted_pearson(true_d0_um, fitted, weights))
            smooth_pulls[label].append(weighted_pull(true_d0_um, fitted, weights))

    fig, ax = plt.subplots(figsize=(9, 5.4), facecolor="white")
    for label, _, _ in VIEWS:
        ax.plot(grid_gev, smooth_correlations[label], color=BAR_COLORS[label], linewidth=2.6, label=label)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(
        xlabel="true pT (GeV)",
        ylabel="local Pearson r(circle-fit d0, true d0)",
        title="Gaussian-smoothed d0 Pearson correlation vs energy",
        xlim=(5, 195), ylim=(-0.15, 1.0),
    )
    ax.grid(color="0.82", alpha=0.55, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.text(
        0.5, -0.16,
        f"Gaussian neighborhood width = {GAUSSIAN_WIDTH_GEV:.0f} GeV",
        transform=ax.transAxes, ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_pearson_vs_energy_gaussian.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.4), facecolor="white")
    for label, _, _ in VIEWS:
        ax.plot(grid_gev, smooth_pulls[label], color=BAR_COLORS[label], linewidth=2.6, label=label)
    ax.set(
        xlabel="true pT (GeV)",
        ylabel="local relative RMSE",
        title="Gaussian-smoothed d0 relative RMSE vs pT",
        xlim=(5, 195),
    )
    ax.grid(color="0.82", alpha=0.55, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.text(
        0.5, -0.18,
        f"Gaussian neighborhood width = {GAUSSIAN_WIDTH_GEV:.0f} GeV"
        "     |     relative RMSE = weighted RMSE / weighted SD(true d0)",
        transform=ax.transAxes, ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_relative_rmse_vs_energy_gaussian.png", dpi=180)
    plt.close(fig)
    print("Wrote circle-fit d0 energy plots")


if __name__ == "__main__":
    main()
