"""NN predicted sigma versus empirical d0 resolution in the fixed-pT bins.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python eta-vs-param/plot_nn_fixed_pt_sigma_comparison.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from paired_nn_tracks import load_paired_tracks

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent.parent / "SimToRecoDL/fastfitcompare/plots/paired_validation_predictions.npz"
CURVES = HERE / "plots/nn_predicted_vs_measured_sigma_vs_eta_fixed_pt.png"
PARITY = HERE / "plots/nn_predicted_vs_measured_sigma_parity_fixed_pt.png"
ETA_EDGES = np.arange(0, 0.901, 0.1)
PT_CENTERS = (10, 100)
RELATIVE_HALF_WIDTH = 0.05
BOOTSTRAPS = 2000
COLORS = {10: "#1947e5", 100: "#db2525"}


def load():
    tracks = load_paired_tracks()
    with np.load(ARCHIVE) as saved:
        if saved["target_cols"].tolist()[3] != "pca_dxy":
            raise ValueError("Unexpected archive target order")
        if not np.array_equal(saved["y_nn"][:, 3], tracks.nn_d0_cm.to_numpy()):
            raise ValueError("Sigma archive is not aligned with the NN predictions")
        sigma = saved["y_sigma"][:, 3].astype(float) * 1e4
    if sigma.shape != (len(tracks),) or not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Missing or invalid per-track predicted d0 sigma")
    residual = (tracks.nn_d0_cm.to_numpy(dtype=float)
                - tracks.true_d0_cm.to_numpy(dtype=float)) * 1e4
    return tracks.true_pt_gev.to_numpy(), tracks.abs_true_eta.to_numpy(), residual, sigma


def summarize(pt, eta, residual, sigma):
    rng = np.random.default_rng(42)
    rows = []
    for center in PT_CENTERS:
        in_pt = np.abs(pt - center) <= center * RELATIVE_HALF_WIDTH
        for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            selected = in_pt & (eta >= lo) & (eta < hi)
            n = int(selected.sum())
            if n < 2:
                continue
            errors = residual[selected]
            expected = float(np.sqrt(np.mean(sigma[selected] ** 2)))
            measured = float(np.std(errors, ddof=1))
            row = dict(pt=center, eta=(lo + hi) / 2, n=n,
                       predicted_sigma=expected, measured_sigma=measured,
                       measured_lo=np.nan, measured_hi=np.nan)
            if n >= 10:
                indices = rng.integers(0, n, (BOOTSTRAPS, n))
                widths = np.std(errors[indices], axis=1, ddof=1)
                row["measured_lo"], row["measured_hi"] = np.quantile(widths, (0.16, 0.84))
            rows.append(row)
    return rows


def style(ax):
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", linestyle=":", color="0.84")


def plot_curves(rows):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for center in PT_CENTERS:
        group = [row for row in rows if row["pt"] == center]
        x = np.array([row["eta"] for row in group])
        predicted = np.array([row["predicted_sigma"] for row in group])
        measured = np.array([row["measured_sigma"] for row in group])
        color = COLORS[center]
        ax.plot(x, predicted, "o--", color=color, markersize=4,
                linewidth=1.5, label=rf"NN predicted $\sigma$ · {center} GeV")
        if center == 10:
            ax.plot(x, measured, "s-", color=color, markerfacecolor="white",
                    markersize=4.5, linewidth=1.5,
                    label="Residual SD · 10 GeV (2–5 tracks/bin)")
        else:
            lower = np.array([row["measured_lo"] for row in group])
            upper = np.array([row["measured_hi"] for row in group])
            ax.errorbar(x, measured,
                        yerr=np.vstack((measured - lower, upper - measured)),
                        fmt="s-", color=color, markersize=4.5,
                        linewidth=1.6, capsize=2.5,
                        label="Residual SD · 100 GeV")
    ax.set_yscale("log")
    ax.set_xlim(0, 4)
    ax.set_ylim(1, 5000)
    ax.set_xticks(np.arange(0, 4.1, 0.5))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(r"$d_0$ sigma [$\mu$m]")
    ax.set_title(r"NN predicted sigma and measured resolution — nearly constant $p_T$")
    ax.axvline(0.9, color="0.55", linestyle="--", linewidth=0.8)
    ax.text(1.1, 4, r"No tracks beyond $|\eta|=0.9$ in this sample",
            color="0.4", fontsize=9)
    style(ax)
    handles, labels = ax.get_legend_handles_labels()
    unavailable = Line2D([], [], linestyle="none", marker="none")
    ax.legend([unavailable, *handles],
              [r"$p_T\approx1$ GeV: unavailable (no tracks within ±5%)", *labels],
              loc="upper left", frameon=False, fontsize=8.5)
    CURVES.parent.mkdir(exist_ok=True)
    fig.savefig(CURVES, dpi=240)
    plt.close(fig)


def plot_parity(rows):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.plot([1, 40], [1, 40], "k--", linewidth=1.2, label="Predicted = measured")
    for center in PT_CENTERS:
        group = [row for row in rows if row["pt"] == center]
        predicted = np.array([row["predicted_sigma"] for row in group])
        measured = np.array([row["measured_sigma"] for row in group])
        color = COLORS[center]
        if center == 10:
            ax.plot(predicted, measured, "s", linestyle="none", color=color,
                    markerfacecolor="white", markersize=6,
                    label="10 GeV · 2–5 tracks/bin")
        else:
            lower = np.array([row["measured_lo"] for row in group])
            upper = np.array([row["measured_hi"] for row in group])
            ax.errorbar(predicted, measured,
                        yerr=np.vstack((measured - lower, upper - measured)),
                        fmt="s", linestyle="none", color=color,
                        markersize=5, capsize=2,
                        label="100 GeV · 20–38 tracks/bin")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 40)
    ax.set_ylim(1, 40)
    ax.set_xlabel(r"NN predicted $\sqrt{\langle\sigma_{d_0}^2\rangle}$ [$\mu$m]")
    ax.set_ylabel(r"Measured residual SD $\hat\sigma_{d_0}$ [$\mu$m]")
    ax.set_title(r"NN sigma calibration by fixed-$p_T$, 0.1-wide $|\eta|$ bin")
    style(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.text(0.98, 0.05, "Above equality: uncertainty is too small for the observed spread",
            ha="right", va="bottom", transform=ax.transAxes, fontsize=8.5, color="0.35")
    PARITY.parent.mkdir(exist_ok=True)
    fig.savefig(PARITY, dpi=240)
    plt.close(fig)


def main():
    rows = summarize(*load())
    plot_curves(rows)
    plot_parity(rows)
    print(CURVES)
    print(PARITY)
    for center in PT_CENTERS:
        group = [row for row in rows if row["pt"] == center]
        ratios = [row["measured_sigma"] / row["predicted_sigma"] for row in group]
        print(f"{center} GeV: {len(group)} bins, measured/predicted range "
              f"{min(ratios):.2f}–{max(ratios):.2f}")


if __name__ == "__main__":
    main()
