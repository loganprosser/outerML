"""CERN-style Kasa d0 residual sigma versus |eta| at nearly fixed true pT.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python small-NN/eta-vs-param/plot_kasa_cern_style.py
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
CODEX = HERE.parents[1] / "d0-recovery" / "codex"
sys.path.insert(0, str(CODEX / "scripts"))
import common
from helix_fit import FitError, algebraic_seed

CUTOFF_CM = 19.499369487691943
CENTERS_GEV = (1, 10, 100)
RELATIVE_HALF_WIDTH = 0.05
ETA_EDGES = np.arange(0, 0.901, 0.1)
MIN_TRACKS = 10
BOOTSTRAPS = 2000
OUTPUT = HERE / "plots/kasa_d0_residual_sigma_vs_eta_fixed_pt.png"


def bootstrap_interval(errors, rng):
    indices = rng.integers(0, len(errors), (BOOTSTRAPS, len(errors)))
    widths = np.std(errors[indices], axis=1, ddof=1)
    return np.quantile(widths, (0.16, 0.84))


def main():
    data = common.load_tracks()
    truth = data["truth"]
    pt = np.abs(1 / truth[:, 0])
    eta = np.abs(truth[:, 1])
    groups = {}
    selected_indices = set()
    for center in CENTERS_GEV:
        half_width = center * RELATIVE_HALF_WIDTH
        indices = np.flatnonzero(np.abs(pt - center) <= half_width)
        groups[center] = indices
        selected_indices.update(indices.tolist())

    predictions = {}
    for index in sorted(selected_indices):
        hits = common.track_hits(data, index, CUTOFF_CM)
        try:
            predictions[index] = algebraic_seed(hits)[3] * 1e4
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            predictions[index] = np.nan

    # The same deterministic fit already has a saved validation result. Check
    # the recomputation before using all available tracks for narrow pT bins.
    with np.load(CODEX / "data/train_val_split.npz") as split:
        validation_idx = split["val_idx"]
    with np.load(CODEX / "results/outer_only_circle_method_predictions.npz") as saved:
        archived = saved["kasa_circle"] * 1e4
    validation_position = {int(index): position for position, index in enumerate(validation_idx)}
    check_indices = sorted(selected_indices.intersection(validation_position))
    if check_indices:
        computed = np.array([predictions[index] for index in check_indices])
        expected = np.array([archived[validation_position[index]] for index in check_indices])
        if not np.allclose(computed, expected, rtol=0, atol=1e-5, equal_nan=True):
            raise ValueError("Recomputed Kasa values disagree with saved validation predictions")

    # Match the reference's 3:2 aspect and axis limits, then export more pixels.
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    colors = {10: "#1947e5", 100: "#db2525"}
    rng = np.random.default_rng(42)
    counts = {}
    for center in (10, 100):
        indices = groups[center]
        centers, widths, low, high, per_bin = [], [], [], [], []
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            in_bin = indices[(eta[indices] >= elo) & (eta[indices] < ehi)]
            residuals = np.array([
                predictions[index] - truth[index, 3] * 1e4
                for index in in_bin if np.isfinite(predictions[index])
            ])
            per_bin.append(len(residuals))
            centers.append((elo + ehi) / 2)
            if len(residuals) >= MIN_TRACKS:
                widths.append(np.std(residuals, ddof=1))
                interval = bootstrap_interval(residuals, rng)
                low.append(interval[0])
                high.append(interval[1])
            else:
                widths.append(np.nan)
                low.append(np.nan)
                high.append(np.nan)
        counts[center] = per_bin
        x, y = np.asarray(centers), np.asarray(widths)
        lower, upper = np.asarray(low), np.asarray(high)
        valid = np.isfinite(y)
        ax.errorbar(x[valid], y[valid],
                    yerr=np.vstack((y[valid] - lower[valid], upper[valid] - y[valid])),
                    fmt="s-", color=colors[center], markersize=4.5,
                    linewidth=1.6, capsize=2.5,
                    label=rf"$p_T \approx {center}$ GeV (±5%, $N={len(indices)}$)")

    ax.set_yscale("log")
    ax.set_xlim(0, 4)
    ax.set_ylim(1, 5000)
    ax.set_xticks(np.arange(0, 4.1, 0.5))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(r"$\hat\sigma_{d_0}$ from Kasa residuals [$\mu$m]")
    ax.set_title(r"Transverse impact parameter error — nearly constant $p_T$ across $|\eta|$")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvline(0.9, color="0.55", linestyle="--", linewidth=0.8)
    ax.text(1.1, 4, r"No tracks beyond $|\eta|=0.9$ in this sample",
            color="0.4", fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    unavailable = Line2D([], [], linestyle="none", marker="none")
    ax.legend([unavailable, *handles],
              [r"$p_T\approx1$ GeV: unavailable (no tracks within ±5%)", *labels],
              loc="upper left",
              frameon=False, fontsize=9)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=240)
    plt.close(fig)
    print(OUTPUT)
    for center in CENTERS_GEV:
        print(f"{center} GeV ±5%: {len(groups[center])} tracks")
        if center in counts:
            print(f"  eta-bin valid counts: {counts[center]}")


if __name__ == "__main__":
    main()
