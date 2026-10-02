"""Outer-only Kasa fit: parameter RMSE grouped by exact number of fit hits."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "outerml-kasa-hitcount-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common  # noqa: E402
from helix_fit import FitError, algebraic_seed  # noqa: E402


OUTER_CUTOFF_CM = 19.499369487691943
SCALES = np.array([1, 1, 1, 10_000, 1])
LABELS = [
    ("pca_c", "$q/p_T$ (GeV$^{-1}$)"),
    ("pca_eta", "$\\eta$"),
    ("pca_phi", "$\\phi$ (rad)"),
    ("pca_dxy", "$d_0$ ($\\mu$m)"),
    ("pca_dz", "$z_0$ (cm)"),
]


def fit_tracks() -> pd.DataFrame:
    data = common.load_tracks()
    rows = []
    for index, (event, sim_idx) in enumerate(data["ids"]):
        hits = common.track_hits(data, index, OUTER_CUTOFF_CM)
        if len(hits) < 3:
            continue
        if not np.all(hits[:, 4] == 4):
            raise ValueError("Outer-only cutoff retained a non-outer hit")
        try:
            prediction = algebraic_seed(hits)
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            prediction = np.full(5, np.nan)
        truth = data["truth"][index]
        error = prediction - truth
        error[2] = common.wrap_angle(error[2])
        row = {"event": int(event), "sim_idx": int(sim_idx), "n_hits": len(hits), "fit_ok": bool(np.isfinite(prediction).all())}
        for column, (name, _) in enumerate(LABELS):
            row[f"true_{name}"] = truth[column]
            row[f"fit_{name}"] = prediction[column]
            row[f"error_{name}"] = error[column] * SCALES[column]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(tracks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n_hits, group in tracks.groupby("n_hits", sort=True):
        valid = group[group["fit_ok"]]
        row = {"n_hits": int(n_hits), "n_tracks": len(group), "n_fitted": len(valid)}
        for name, _ in LABELS:
            errors = valid[f"error_{name}"].to_numpy()
            row[f"rmse_{name}"] = float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan
            row[f"bias_{name}"] = float(np.mean(errors)) if len(errors) else np.nan
            absolute = np.abs(errors)
            row[f"median_abs_{name}"] = float(np.median(absolute)) if len(errors) else np.nan
            row[f"p68_abs_{name}"] = float(np.percentile(absolute, 68.27)) if len(errors) else np.nan
            row[f"p95_abs_{name}"] = float(np.percentile(absolute, 95)) if len(errors) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_rmse(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    count = summary["n_fitted"].to_numpy()
    n_hits = summary["n_hits"].to_numpy()
    well_populated = count >= 100
    for ax, (name, unit) in zip(axes.flat[:5], LABELS):
        values = summary[f"rmse_{name}"].to_numpy()
        ax.plot(n_hits[well_populated], values[well_populated], "o-", color="#327e9a", linewidth=2)
        ax.set(title=name, xlabel="Outer hits used in fit", ylabel=f"RMSE in {unit}", xticks=n_hits[well_populated])
        ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
        ax.set_axisbelow(True)

    ax = axes.flat[5]
    ax.bar(n_hits, count, color="#327e9a", width=0.75)
    ax.set(title="Tracks per hit count", xlabel="Outer hits used in fit", ylabel="Successful fits", xticks=n_hits)
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Outer-only Kasa fit: RMSE by hit count (groups with at least 100 tracks)", fontsize=15)
    fig.savefig(HERE / "rmse_vs_hit_count.png", dpi=180)
    plt.close(fig)


def plot_robust(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    count = summary["n_fitted"].to_numpy()
    n_hits = summary["n_hits"].to_numpy()
    well_populated = count >= 100
    metrics = [
        ("median_abs", "Median |error|", "#327e9a"),
        ("p68_abs", "68% |error|", "#df8b31"),
        ("p95_abs", "95% |error|", "#9b5d91"),
    ]
    for ax, (name, unit) in zip(axes.flat[:5], LABELS):
        for metric, label, color in metrics:
            values = summary[f"{metric}_{name}"].to_numpy()
            ax.plot(n_hits[well_populated], values[well_populated], "o-", color=color, linewidth=1.8, label=label)
        ax.set(title=name, xlabel="Outer hits used in fit", ylabel=f"Absolute error in {unit}", xticks=n_hits[well_populated])
        ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
        ax.set_axisbelow(True)
    axes.flat[0].legend(frameon=False, fontsize=9)

    ax = axes.flat[5]
    ax.bar(n_hits, count, color="#327e9a", width=0.75)
    ax.set(title="Tracks per hit count", xlabel="Outer hits used in fit", ylabel="Successful fits", xticks=n_hits)
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Outer-only Kasa fit: typical errors and tails (groups with at least 100 tracks)", fontsize=15)
    fig.savefig(HERE / "robust_error_vs_hit_count.png", dpi=180)
    plt.close(fig)


def plot_dxy_detail(summary: pd.DataFrame) -> None:
    panels = [
        ("rmse_pca_dxy", "RMSE", "µm"),
        ("median_abs_pca_dxy", "Median absolute error", "µm"),
        ("p68_abs_pca_dxy", "68% absolute-error threshold", "µm"),
        ("p95_abs_pca_dxy", "95% absolute-error threshold", "µm"),
        ("bias_pca_dxy", "Mean signed error (bias)", "µm"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    count = summary["n_fitted"].to_numpy()
    n_hits = summary["n_hits"].to_numpy()
    well_populated = count >= 100
    for ax, (column, title, unit) in zip(axes.flat[:5], panels):
        values = summary[column].to_numpy()
        ax.plot(n_hits[well_populated], values[well_populated], "o-", color="#327e9a", linewidth=2)
        if column.startswith("bias_"):
            ax.axhline(0, color="#777777", linewidth=1)
        ax.set(title=title, xlabel="Outer hits used in fit", ylabel=unit, xticks=n_hits[well_populated])
        ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
        ax.set_axisbelow(True)
    ax = axes.flat[5]
    ax.bar(n_hits, count, color="#327e9a", width=0.75)
    ax.set(title="Tracks per hit count", xlabel="Outer hits used in fit", ylabel="Successful fits", xticks=n_hits)
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Outer-only Kasa fit: d₀ error (groups with at least 100 tracks)", fontsize=15)
    fig.savefig(HERE / "dxy_error_vs_hit_count.png", dpi=180)
    plt.close(fig)


def main() -> None:
    tracks = fit_tracks()
    summary = summarize(tracks)
    tracks.to_csv(HERE / "per_track_errors.csv", index=False)
    summary.to_csv(HERE / "rmse_by_hit_count.csv", index=False)
    plot_rmse(summary)
    plot_robust(summary)
    plot_dxy_detail(summary)
    print(f"{len(tracks):,} tracks; {int(tracks['fit_ok'].sum()):,} successful Kasa fits")
    print(summary[["n_hits", "n_fitted", "rmse_pca_dxy", "median_abs_pca_dxy", "p68_abs_pca_dxy", "p95_abs_pca_dxy"]].to_string(index=False))


if __name__ == "__main__":
    main()
