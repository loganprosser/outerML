"""CERN-style residual-NN d0 width at nearly fixed true pT.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python small-NN/eta-vs-param/plot_nn_cern_style.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from paired_nn_tracks import load_paired_tracks

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "plots/nn_d0_residual_sigma_vs_eta_fixed_pt.png"
ETA_EDGES = np.arange(0, 0.901, 0.1)
CENTERS_GEV = (1, 10, 100)
RELATIVE_HALF_WIDTH = 0.05
BOOTSTRAPS = 2000


def bootstrap_interval(errors, rng):
    indices = rng.integers(0, len(errors), (BOOTSTRAPS, len(errors)))
    widths = np.std(errors[indices], axis=1, ddof=1)
    return np.quantile(widths, (0.16, 0.84))


def main():
    tracks = load_paired_tracks()
    pt = tracks.true_pt_gev.to_numpy()
    eta = tracks.abs_true_eta.to_numpy()
    residual_um = (tracks.nn_d0_cm.to_numpy() - tracks.true_d0_cm.to_numpy()) * 1e4
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    rng = np.random.default_rng(42)
    counts = {}
    for center, color in ((10, "#1947e5"), (100, "#db2525")):
        selected = np.abs(pt - center) <= center * RELATIVE_HALF_WIDTH
        x, widths, low, high, bin_counts = [], [], [], [], []
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            values = residual_um[selected & (eta >= elo) & (eta < ehi)]
            n = len(values)
            x.append((elo + ehi) / 2)
            bin_counts.append(n)
            widths.append(np.std(values, ddof=1) if n >= 2 else np.nan)
            if n >= 10:
                interval = bootstrap_interval(values, rng)
                low.append(interval[0])
                high.append(interval[1])
            else:
                low.append(np.nan)
                high.append(np.nan)
        counts[center] = bin_counts
        x, widths = np.asarray(x), np.asarray(widths)
        if center == 10:
            ax.plot(x, widths, "s--", color=color, markerfacecolor="white",
                    markersize=4.5, linewidth=1.4,
                    label=rf"$p_T \approx 10$ GeV (±5%, $N={selected.sum()}$; sparse)")
        else:
            lower, upper = np.asarray(low), np.asarray(high)
            valid = np.isfinite(widths)
            ax.errorbar(x[valid], widths[valid],
                        yerr=np.vstack((widths[valid] - lower[valid],
                                        upper[valid] - widths[valid])),
                        fmt="s-", color=color, markersize=4.5,
                        linewidth=1.6, capsize=2.5,
                        label=rf"$p_T \approx 100$ GeV (±5%, $N={selected.sum()}$)")

    ax.set_yscale("log")
    ax.set_xlim(0, 4)
    ax.set_ylim(1, 5000)
    ax.set_xticks(np.arange(0, 4.1, 0.5))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(r"$\hat\sigma_{d_0}$ from NN residuals [$\mu$m]")
    ax.set_title(r"Transverse impact parameter error — nearly constant $p_T$ across $|\eta|$")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvline(0.9, color="0.55", linestyle="--", linewidth=0.8)
    ax.text(1.1, 4, r"No tracks beyond $|\eta|=0.9$ in this sample",
            color="0.4", fontsize=9)
    ax.text(1.1, 7, "10 GeV: 2–5 tracks/bin; widths are unstable and have no error bars",
            color="#1947e5", fontsize=8.5)
    handles, labels = ax.get_legend_handles_labels()
    unavailable = Line2D([], [], linestyle="none", marker="none")
    ax.legend([unavailable, *handles],
              [r"$p_T\approx1$ GeV: unavailable (no tracks within ±5%)", *labels],
              loc="upper left", frameon=False, fontsize=9)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=240)
    plt.close(fig)
    print(OUTPUT)
    for center in CENTERS_GEV:
        selected = np.abs(pt - center) <= center * RELATIVE_HALF_WIDTH
        print(f"{center} GeV ±5%: {selected.sum()} tracks")
        if center in counts:
            print(f"  eta-bin counts: {counts[center]}")


if __name__ == "__main__":
    main()
