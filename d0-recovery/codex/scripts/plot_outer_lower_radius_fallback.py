"""Stress-test an outer-preferred fit with lower-radius hit fallback."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common
from helix_fit import FitError, algebraic_seed


METHODS = (
    ("all preferred-radius hits", "#7138C7", "#4C1D95"),
    ("all preferred + lower-radius fallback", "#F2388A", "#BE185D"),
)


def fit_or_nan(hits):
    try:
        return algebraic_seed(hits)
    except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.full(5, np.nan)


def choose(hits: np.ndarray, cutoff: float, fallback: bool) -> np.ndarray:
    hits = hits[np.argsort(hits[:, 3])]
    preferred = hits[hits[:, 3] >= cutoff]
    if len(preferred) >= 3:
        return preferred
    if not fallback:
        return preferred[:0]
    # Preserve every preferred high-radius hit and fill the missing slots with
    # the closest measurements immediately below the requested radius.
    lower = hits[hits[:, 3] < cutoff][::-1]
    needed = 3 - len(preferred)
    filled = np.concatenate([preferred, lower[:needed]])
    return filled[np.argsort(filled[:, 3])] if len(filled) >= 3 else filled[:0]


def pull(actual, fitted):
    valid = np.isfinite(actual) & np.isfinite(fitted)
    actual, fitted = actual[valid], fitted[valid]
    sigma = np.std(actual, ddof=1)
    return float(np.sqrt(np.mean(((fitted - actual) / sigma) ** 2))) if len(actual) > 1 and sigma > 0 else np.nan


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        validation = split["val_idx"]
    truth = data["truth"][validation, 3] * 1e4
    cutoffs = np.asarray([value for value in common.load_cutoffs() if value >= 19.499])
    predictions = {}
    rows = []

    for label, _, _ in METHODS:
        use_fallback = label == "all preferred + lower-radius fallback"
        for cutoff in cutoffs:
            predicted = np.full(len(validation), np.nan)
            for output_index, track_index in enumerate(validation):
                start, stop = data["offsets"][track_index : track_index + 2]
                selected = choose(data["hits"][start:stop], cutoff, use_fallback)
                if len(selected) >= 3:
                    predicted[output_index] = fit_or_nan(selected)[3] * 1e4
            key = f"{'fallback' if use_fallback else 'strict'}__cutoff_{cutoff:.4f}"
            predictions[key] = predicted
            valid = np.isfinite(truth) & np.isfinite(predicted)
            rows.append({
                "method": label, "preferred_radius_cutoff_cm": cutoff,
                "pearson_r": common.pearson(truth, predicted), "relative_rmse": pull(truth, predicted),
                "n_validation": int(valid.sum()), "coverage": float(valid.mean()),
            })

    with (common.RESULTS_DIR / "outer_lower_radius_fallback_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        common.RESULTS_DIR / "outer_lower_radius_fallback_predictions.npz",
        truth_d0_um=truth, cutoffs=cutoffs, **predictions,
    )

    shown = [19.4994, 60.3366, 77.3509, 97.1550]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharex=True, sharey=True)
    for row_index, (label, color, _) in enumerate(METHODS):
        prefix = "fallback" if label == "all preferred + lower-radius fallback" else "strict"
        for column, requested in enumerate(shown):
            cutoff = float(cutoffs[np.argmin(np.abs(cutoffs - requested))])
            predicted = predictions[f"{prefix}__cutoff_{cutoff:.4f}"]
            valid = np.isfinite(truth) & np.isfinite(predicted)
            ax = axes[row_index, column]
            ax.scatter(truth[valid], predicted[valid], s=5, alpha=0.20, linewidths=0, color=color, rasterized=True)
            ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.8)
            ax.set(xlim=(-40, 40), ylim=(-100, 100))
            ax.set_title(
                f"preferred r >= {cutoff:.1f} cm, n={valid.sum():,}\n"
                f"Pearson r={common.pearson(truth, predicted):.3f}   relative RMSE={pull(truth, predicted):.2f}",
                fontsize=8.3,
            )
            if column == 0:
                ax.set_ylabel(f"{label}\ncircle-fit d0 (um)")
            if row_index == 1:
                ax.set_xlabel("true d0 (um)")
            ax.grid(alpha=0.15)
    fig.suptitle("Outer-preferred circle fit with lower-radius hit fallback")
    fig.text(0.5, 0.01, "relative RMSE = RMSE(fit - truth) / SD(true d0)", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(common.PLOTS_DIR / "outer_lower_radius_fallback_dxy_scatter_by_cutoff.png", dpi=180)
    plt.close(fig)

    for metric, ylabel, title, filename in (
        ("pearson_r", "Pearson r(circle-fit d0, true d0)", "d0 Pearson correlation with lower-radius fallback", "outer_lower_radius_fallback_dxy_pearson_vs_cutoff.png"),
        ("relative_rmse", "relative RMSE", "d0 relative RMSE with lower-radius fallback", "outer_lower_radius_fallback_dxy_relative_rmse_vs_cutoff.png"),
    ):
        fig, (ax, coverage_ax) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        for label, color, _ in METHODS:
            selected = [row for row in rows if row["method"] == label]
            ax.plot(cutoffs, [row[metric] for row in selected], marker="o", linewidth=2.3, color=color, label=label)
            coverage_ax.plot(cutoffs, [100 * row["coverage"] for row in selected], marker="o", linewidth=2.0, color=color)
        if metric == "pearson_r":
            ax.axhline(0, color="black", linewidth=0.7)
        ax.set(ylabel=ylabel, title=title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        coverage_ax.set(xlabel="preferred minimum hit radius (cm)", ylabel="fit coverage (%)", ylim=(-3, 103))
        coverage_ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / filename, dpi=180)
        plt.close(fig)
    print("Wrote lower-radius fallback benchmark and plots")


if __name__ == "__main__":
    main()
