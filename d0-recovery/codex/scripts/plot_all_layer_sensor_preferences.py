"""Plot baseline versus trained sensor-side preference using every outer layer."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


CURVE_EDGES = np.arange(0.0, 201.0, 25.0)
SCATTER_EDGES = np.arange(0.0, 201.0, 50.0)
METHODS = (
    ("lower preferred in every layer", "lower_preferred_all_layers", "#7138C7", "#4C1D95"),
    ("trained sensor preference, every layer", "training_optimal_all_layers", "#F2388A", "#BE185D"),
)


def mask(pt, low, high, final):
    return (pt >= low) & (pt <= high if final else pt < high)


def pull(actual, fitted):
    valid = np.isfinite(actual) & np.isfinite(fitted)
    actual, fitted = actual[valid], fitted[valid]
    sigma = np.std(actual, ddof=1)
    return float(np.sqrt(np.mean(((fitted - actual) / sigma) ** 2))) if len(actual) > 1 and sigma > 0 else np.nan


def main():
    with np.load(common.RESULTS_DIR / "all_layer_sensor_preference_predictions.npz") as saved:
        truth = saved["truth"][:, 3] * 1e4
        pt = saved["true_pt"]
        predictions = {label: saved[key][:, 3] * 1e4 for label, key, _, _ in METHODS}

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharex=True, sharey=True)
    for row, (label, _, color, _) in enumerate(METHODS):
        for column, (low, high) in enumerate(zip(SCATTER_EDGES[:-1], SCATTER_EDGES[1:])):
            selected = mask(pt, low, high, column == len(SCATTER_EDGES) - 2)
            actual, fitted = truth[selected], predictions[label][selected]
            valid = np.isfinite(actual) & np.isfinite(fitted)
            ax = axes[row, column]
            ax.scatter(actual[valid], fitted[valid], s=5, alpha=0.20, linewidths=0, color=color, rasterized=True)
            ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.8)
            ax.set(xlim=(-40, 40), ylim=(-80, 80))
            ax.set_title(
                f"{low:.0f}-{high:.0f} GeV, n={valid.sum():,}\n"
                f"Pearson r={common.pearson(actual, fitted):.3f}   relative RMSE={pull(actual, fitted):.2f}",
                fontsize=8.5,
            )
            if column == 0:
                ax.set_ylabel(f"{label}\ncircle-fit d0 (um)")
            if row == 1:
                ax.set_xlabel("true d0 (um)")
            ax.grid(alpha=0.15)
    fig.suptitle("Outer-only circle fit using every available layer")
    fig.text(0.5, 0.01, "relative RMSE = RMSE(fit - truth) / SD(true d0 in bin)", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(common.PLOTS_DIR / "all_layer_sensor_preference_dxy_scatter_by_energy.png", dpi=180)
    plt.close(fig)

    labels = [f"{low:.0f}-{high:.0f}" for low, high in zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])]
    positions = np.arange(len(labels))
    values = {metric: {label: [] for label, *_ in METHODS} for metric in ("pearson", "pull")}
    for label, *_ in METHODS:
        for index, (low, high) in enumerate(zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])):
            selected = mask(pt, low, high, index == len(CURVE_EDGES) - 2)
            actual, fitted = truth[selected], predictions[label][selected]
            values["pearson"][label].append(common.pearson(actual, fitted))
            values["pull"][label].append(pull(actual, fitted))

    width = 0.38
    for metric, ylabel, title, filename, ylim in (
        ("pearson", "Pearson r(circle-fit d0, true d0)", "All-layer d0 Pearson correlation by energy bin", "all_layer_sensor_preference_dxy_pearson_by_energy.png", (-0.15, 1.0)),
        ("pull", "relative RMSE", "All-layer d0 relative RMSE by pT bin", "all_layer_sensor_preference_dxy_relative_rmse_by_energy.png", None),
    ):
        fig, ax = plt.subplots(figsize=(10, 5.4), facecolor="white")
        for index, (label, _, color, edge) in enumerate(METHODS):
            bars = ax.bar(
                positions + (index - 0.5) * width, values[metric][label], width,
                color=color, edgecolor=edge, linewidth=0.8, label=label, zorder=3,
            )
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color="#2B2135")
        if metric == "pearson":
            ax.axhline(0, color="black", linewidth=0.7)
        ax.set_xticks(positions, labels)
        ax.set(xlabel="true pT bin (GeV)", ylabel=ylabel, title=title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", color="0.82", alpha=0.55, linewidth=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=2, loc="upper right")
        if metric == "pull":
            ax.text(0.5, -0.16, "relative RMSE = RMSE(fit - truth) / SD(true d0 in bin)", transform=ax.transAxes, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05 if metric == "pull" else 0, 1, 1))
        fig.savefig(common.PLOTS_DIR / filename, dpi=180)
        plt.close(fig)
    print("Wrote all-layer sensor-preference plots")


if __name__ == "__main__":
    main()
