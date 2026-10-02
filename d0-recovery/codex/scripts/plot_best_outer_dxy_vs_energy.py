"""Energy dependence of the best inclusive outer-only d0 model."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


METHOD = "xgboost_all_distinct_triplets"
COLOR = "#F2388A"
EDGE = "#BE185D"
CURVE_EDGES = np.arange(0.0, 201.0, 25.0)
SCATTER_EDGES = np.arange(0.0, 201.0, 50.0)


def bin_mask(pt, low, high, final):
    return (pt >= low) & (pt <= high if final else pt < high)


def pull(actual, predicted):
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    sigma = np.std(actual, ddof=1)
    return float(np.sqrt(np.mean(((predicted - actual) / sigma) ** 2))) if len(actual) > 1 and sigma > 0 else np.nan


def main():
    with (
        np.load(common.RESULTS_DIR / "all_triplets_outer_dxy_predictions.npz") as predictions,
        np.load(common.DATA_DIR / "tracks.npz") as data,
        np.load(common.DATA_DIR / "train_val_split.npz") as split,
    ):
        validation = split["val_idx"]
        truth = predictions["truth_dxy_um"].copy()
        predicted = predictions[METHOD].copy()
        pt = 1.0 / np.abs(data["truth"][validation, 0])

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.1), sharex=True, sharey=True)
    for index, (ax, low, high) in enumerate(zip(axes, SCATTER_EDGES[:-1], SCATTER_EDGES[1:])):
        selected = bin_mask(pt, low, high, index == len(SCATTER_EDGES) - 2)
        actual, fitted = truth[selected], predicted[selected]
        valid = np.isfinite(actual) & np.isfinite(fitted)
        correlation = common.pearson(actual, fitted)
        ax.scatter(actual[valid], fitted[valid], s=6, alpha=0.23, linewidths=0, color=COLOR, rasterized=True)
        ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.8)
        ax.set(xlim=(-40, 40), ylim=(-40, 40), xlabel="true d0 (um)")
        ax.set_title(
            f"{low:.0f}-{high:.0f} GeV, n={valid.sum():,}\n"
            f"Pearson r={correlation:.3f}   relative RMSE={pull(actual, fitted):.2f}",
            fontsize=8.8,
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("predicted d0 (um)")
    fig.suptitle("Pseudo-Huber XGBoost outer-only d0 model by true pT bin")
    fig.text(
        0.5, 0.01,
        "pseudo-Huber XGBoost using all distinct-layer circle-triplet features"
        "     |     relative RMSE = RMSE(prediction - truth) / SD(true d0 in bin)",
        ha="center", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(common.PLOTS_DIR / "best_outer_only_dxy_scatter_by_energy.png", dpi=180)
    plt.close(fig)

    valid = np.isfinite(truth) & np.isfinite(predicted)
    correlation = common.pearson(truth, predicted)
    global_pull = pull(truth, predicted)
    fig, ax = plt.subplots(figsize=(6.6, 6.4), facecolor="white")
    ax.scatter(
        truth[valid], predicted[valid], s=7, alpha=0.22, linewidths=0,
        color=COLOR, rasterized=True,
    )
    ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.9)
    ax.set(
        xlim=(-40, 40), ylim=(-40, 40),
        xlabel="true d0 (um)", ylabel="predicted d0 (um)",
    )
    ax.set_title(
        f"Pearson r={correlation:.3f}   relative RMSE={global_pull:.2f}   n={valid.sum():,}",
        fontsize=11,
    )
    ax.grid(alpha=0.15)
    ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Best inclusive outer-only d0 model: pseudo-Huber XGBoost", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(common.PLOTS_DIR / "best_outer_only_dxy_scatter_global.png", dpi=180)
    plt.close(fig)

    labels = [f"{low:.0f}-{high:.0f}" for low, high in zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])]
    correlations, pulls = [], []
    for index, (low, high) in enumerate(zip(CURVE_EDGES[:-1], CURVE_EDGES[1:])):
        selected = bin_mask(pt, low, high, index == len(CURVE_EDGES) - 2)
        correlations.append(common.pearson(truth[selected], predicted[selected]))
        pulls.append(pull(truth[selected], predicted[selected]))
    positions = np.arange(len(labels))

    for values, ylabel, title, filename, ylim in (
        (correlations, "Pearson r(predicted d0, true d0)", "Pseudo-Huber XGBoost d0 Pearson correlation by energy bin", "best_outer_only_dxy_pearson_by_energy.png", (-0.05, 1.0)),
        (pulls, "relative RMSE", "Pseudo-Huber XGBoost d0 relative RMSE by pT bin", "best_outer_only_dxy_relative_rmse_by_energy.png", None),
    ):
        fig, ax = plt.subplots(figsize=(10, 5.4), facecolor="white")
        bars = ax.bar(positions, values, width=0.65, color=COLOR, edgecolor=EDGE, linewidth=0.8, zorder=3)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color="#2B2135")
        ax.set_xticks(positions, labels)
        ax.set(xlabel="true pT bin (GeV)", ylabel=ylabel, title=title)
        if ylim is not None:
            ax.set_ylim(*ylim)
            ax.axhline(0, color="black", linewidth=0.7)
        ax.grid(axis="y", color="0.82", alpha=0.55, linewidth=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        if filename.endswith("relative_rmse_by_energy.png"):
            ax.text(
                0.5, -0.16, "relative RMSE = RMSE(prediction - truth) / SD(true d0 in bin)",
                transform=ax.transAxes, ha="center", fontsize=9,
            )
        fig.tight_layout(rect=(0, 0.05 if filename.endswith("relative_rmse_by_energy.png") else 0, 1, 1))
        fig.savefig(common.PLOTS_DIR / filename, dpi=180)
        plt.close(fig)
    print(
        "Wrote best outer-only d0 plots; "
        f"global Pearson r={correlation:.4f}, relative RMSE={global_pull:.3f}, n={valid.sum():,}"
    )


if __name__ == "__main__":
    main()
