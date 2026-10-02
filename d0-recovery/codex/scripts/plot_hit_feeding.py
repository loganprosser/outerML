"""Plot the hit-feeding benchmark without kernel smoothing."""

from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common

LABELS = {
    "all_available": "all available hits",
    "innermost_3": "3 nearest hits",
    "outermost_3": "3 farthest hits",
    "shortest_span_3": "shortest-span 3",
    "widest_separated_3": "widest-separated 3",
    "max_xy_area_3": "max-area 3",
    "first_2_plus_farthest": "2 nearest + farthest (train optimum)",
}
COLORS = {
    "all_available": "#4C78A8",
    "innermost_3": "#59A14F",
    "outermost_3": "#E45756",
    "shortest_span_3": "#B279A2",
    "widest_separated_3": "#F28E2B",
    "max_xy_area_3": "#EDC948",
    "first_2_plus_farthest": "#76B7B2",
}


def load_rows():
    with (common.RESULTS_DIR / "hit_feeding_correlations.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["pearson_r"] = float(row["pearson_r"])
        row["min_radius_cm"] = float(row["min_radius_cm"])
        row["n_validation"] = int(row["n_validation"])
        if row["strategy"].startswith("training_optimal_"):
            row["strategy"] = "training_optimal"
    return rows


def main() -> None:
    rows = load_rows()
    common.PLOTS_DIR.mkdir(exist_ok=True)

    strategies = list(LABELS)
    views = ["pixel_only", "outer_only", "all_detector"]
    view_labels = ["inner pixel only", "outer tracker only", "inner + outer"]
    values = np.full((len(strategies), len(views)), np.nan)
    for i, strategy in enumerate(strategies):
        for j, view in enumerate(views):
            match = [r for r in rows if r["study"] == "detector_view" and r["parameter"] == "pca_dxy" and r["strategy"] == strategy and r["detector_view"] == view]
            if match:
                values[i, j] = match[0]["pearson_r"]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(views))
    width = 0.10
    for i, strategy in enumerate(strategies):
        ax.bar(x + (i - (len(strategies) - 1) / 2) * width, values[i], width, label=LABELS[strategy], color=COLORS[strategy])
    ax.set_xticks(x, view_labels)
    ax.set(ylabel="Pearson r(predicted d0, true d0)", title="Kasa d0 correlation: which hits are fed to the fit?")
    ax.set_ylim(-0.05, 1.0)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "dxy_correlation_by_hit_strategy_and_detector.png", dpi=180)
    plt.close(fig)

    sweep = [r for r in rows if r["study"] == "radius_sweep" and r["parameter"] == "pca_dxy"]
    shown = ["all_available", "innermost_3", "outermost_3", "widest_separated_3", "first_2_plus_farthest"]
    fig, (ax, coverage_ax) = plt.subplots(
        2, 1, figsize=(9.5, 7.0), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0]},
    )
    for strategy in shown:
        selected = sorted((r for r in sweep if r["strategy"] == strategy), key=lambda r: r["min_radius_cm"])
        ax.plot([r["min_radius_cm"] for r in selected], [r["pearson_r"] for r in selected], marker="o", linewidth=2, label=LABELS[strategy], color=COLORS[strategy])
    ax.axvline(19.4994, color="black", linestyle="--", linewidth=1, label="outer-only boundary")
    ax.set(ylabel="Pearson r(predicted d0, true d0)", title="d0 correlation as inner hits are removed")
    ax.set_ylim(-0.1, 1.0)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    coverage = sorted((r for r in sweep if r["strategy"] == "all_available"), key=lambda r: r["min_radius_cm"])
    coverage_ax.plot(
        [r["min_radius_cm"] for r in coverage],
        [100.0 * r["n_validation"] / 4562.0 for r in coverage],
        marker="o", color="0.25", linewidth=1.8,
    )
    coverage_ax.axvline(19.4994, color="black", linestyle="--", linewidth=1)
    coverage_ax.set(xlabel="minimum retained hit radius (cm)", ylabel="valid fits (%)")
    coverage_ax.set_ylim(-3, 103)
    coverage_ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "dxy_correlation_vs_radius_by_hit_strategy.png", dpi=180)
    plt.close(fig)

    energy = [r for r in rows if r["study"] == "energy" and r["parameter"] == "pca_dxy"]
    shown = ["all_available", "innermost_3", "outermost_3", "widest_separated_3", "first_2_plus_farthest"]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for strategy in shown:
        selected = [r for r in energy if r["strategy"] == strategy]
        centers = [np.mean([float(x) for x in r["pt_bin_GeV"].split("-")]) for r in selected]
        ax.plot(centers, [r["pearson_r"] for r in selected], marker="o", linewidth=2, label=LABELS[strategy], color=COLORS[strategy])
    ax.set(xlabel="true pT bin center (GeV)", ylabel="Pearson r(predicted d0, true d0)", title="Outer-only Kasa d0 correlation versus energy (25 GeV bins)")
    ax.set_xlim(10, 200)
    ax.set_ylim(-0.15, 1.0)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_dxy_correlation_vs_energy_by_hit_strategy.png", dpi=180)
    plt.close(fig)

    # Outer-only five-parameter overview. Display 1-r for the saturated four
    # parameters in annotations as well as the actual correlation by color.
    outer = [r for r in rows if r["study"] == "detector_view" and r["detector_view"] == "outer_only"]
    matrix = np.full((len(strategies), len(common.TARGETS)), np.nan)
    counts = np.zeros_like(matrix)
    for i, strategy in enumerate(strategies):
        for j, parameter in enumerate(common.TARGETS):
            match = [r for r in outer if r["strategy"] == strategy and r["parameter"] == parameter]
            if match:
                matrix[i, j] = match[0]["pearson_r"]
                counts[i, j] = match[0]["n_validation"]
    fig, ax = plt.subplots(figsize=(9.5, 6.3))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.3f}" if value < 0.995 else f"{value:.5f}", ha="center", va="center", color="white" if value < 0.55 else "black", fontsize=8)
    ax.set_xticks(np.arange(len(common.TARGETS)), common.TARGETS)
    ax.set_yticks(np.arange(len(strategies)), [LABELS[s] for s in strategies])
    ax.set(title="Outer-only Kasa fit: Pearson correlation for all five parameters")
    fig.colorbar(image, ax=ax, label="Pearson r(fitted, true)")
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_five_parameter_correlation_by_hit_strategy.png", dpi=180)
    plt.close(fig)

    # All five parameters versus physical energy bins, using the two most
    # interpretable outer-only feeds. No Gaussian smoothing is applied.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    for column, (ax, parameter) in enumerate(zip(axes.flat, common.TARGETS)):
        subset = [r for r in rows if r["study"] == "energy" and r["parameter"] == parameter]
        for strategy in ("all_available", "outermost_3", "first_2_plus_farthest"):
            selected = [r for r in subset if r["strategy"] == strategy]
            centers = [np.mean([float(x) for x in r["pt_bin_GeV"].split("-")]) for r in selected]
            ax.plot(centers, [r["pearson_r"] for r in selected], marker="o", linewidth=1.8, label=LABELS[strategy], color=COLORS[strategy])
        ax.set_title(parameter)
        ax.set_ylim(-0.15 if parameter == "pca_dxy" else 0.85, 1.005)
        ax.grid(alpha=0.2)
        if column >= 3:
            ax.set_xlabel("true pT bin center (GeV)")
        if column % 3 == 0:
            ax.set_ylabel("Pearson r")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", fontsize=9)
    fig.suptitle("Outer-only Kasa: five-parameter correlation versus energy (25 GeV bins)")
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_five_parameter_correlation_vs_energy_by_hit_strategy.png", dpi=180)
    plt.close(fig)

    with (common.RESULTS_DIR / "hit_feeding_optimal_rules.json").open() as handle:
        rules = json.load(handle)
    print("Wrote five hit-feeding plots")
    print("Outer-only training-selected rule:", rules["outer_only"].get("strategy", rules["outer_only"].get("radial_fractions")))


if __name__ == "__main__":
    main()
