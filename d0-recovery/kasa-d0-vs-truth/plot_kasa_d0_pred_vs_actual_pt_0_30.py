"""Plot outer-hit Kasa d0 against truth for a selected true-pT group."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "codex" / "scripts"))
import common
from helix_fit import algebraic_seed

CUTOFF_CM = 19.499369487691943
DISTANCE_UM = 100
PINK = "#f4a7c5"


def mark_distance(ax, actual, predicted, heatmap=None):
    """Show the true 100 µm distance circle, including a square inset."""
    ax.add_patch(Circle((0, 0), DISTANCE_UM, fill=False, edgecolor=PINK,
                        linewidth=2.3, zorder=5))
    inset = ax.inset_axes([0.69, 0.62, 0.28, 0.32])
    if heatmap is None:
        inset.scatter(actual, predicted, s=5, alpha=0.2, color="#2166ac",
                      edgecolors="none", rasterized=True)
    else:
        x_edges, y_edges, counts, norm = heatmap
        inset.pcolormesh(x_edges, y_edges, counts.T, cmap="magma",
                         norm=norm, rasterized=True)
    inset.add_patch(Circle((0, 0), DISTANCE_UM, fill=False, edgecolor=PINK,
                           linewidth=2.2, zorder=5))
    inset.set(xlim=(-120, 120), ylim=(-120, 120), aspect="equal")
    inset.set_xticks([-100, 0, 100])
    inset.set_yticks([-100, 0, 100])
    inset.tick_params(labelsize=7)
    inset.set_title(r"100 $\mu$m distance", fontsize=8, color="#a64d72")
    for spine in inset.spines.values():
        spine.set_edgecolor(PINK)
        spine.set_linewidth(1.3)


def plot_group(data, indices, pt_label, output_stem):
    truth = data["truth"]
    output = HERE / f"{output_stem}.png"
    heatmap_output = HERE / f"{output_stem}_heatmap.png"
    actual = truth[indices, 3] * 1e4  # cm to micrometers
    predicted = np.array([
        algebraic_seed(common.track_hits(data, int(i), CUTOFF_CM))[3] * 1e4
        for i in indices
    ])
    finite = np.isfinite(actual) & np.isfinite(predicted)
    if not finite.all():
        raise ValueError(f"Non-finite d0 values for {np.count_nonzero(~finite)} selected tracks")

    correlation = np.corrcoef(actual, predicted)[0, 1]
    inside_circle = np.count_nonzero(np.hypot(actual, predicted) <= DISTANCE_UM)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.scatter(actual, predicted, s=9, alpha=0.23, color="#2166ac", edgecolors="none", rasterized=True)
    ax.plot([-40, 40], [-40, 40], "--", color="#ba3b2a", lw=1.2, label="ideal: predicted = actual")
    ax.axhline(0, color="0.65", lw=0.6)
    ax.axvline(0, color="0.65", lw=0.6)
    ax.set(xlim=(-40, 40), ylim=(-500, 500),
           xlabel=r"Actual $d_0$ [$\mu$m]", ylabel=r"Kasa predicted $d_0$ [$\mu$m]")
    ax.grid(color="0.87", lw=0.6)
    ax.legend(loc="upper left", fontsize=9)
    mark_distance(ax, actual, predicted)
    fig.suptitle(
        rf"Kasa $d_0$ prediction vs actual | true {pt_label} | "
        rf"$N={len(indices):,}$, Pearson $r={correlation:.3f}$" "\n"
        rf"All cleaned outer hits ($r \geq {CUTOFF_CM:.1f}$ cm); {inside_circle:,} tracks within pink 100 $\mu$m circle",
        fontsize=12,
    )
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output} ({len(indices)} tracks, Pearson r={correlation:.3f})")

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    x_edges = np.linspace(-40, 40, 49)
    y_edges = np.linspace(-500, 500, 81)
    counts, _, _ = np.histogram2d(actual, predicted, bins=(x_edges, y_edges))
    norm = LogNorm(vmin=1, vmax=max(2, counts.max()))
    mesh = ax.pcolormesh(
        x_edges, y_edges, counts.T,
        cmap="magma", norm=norm,
        rasterized=True,
    )
    ax.plot([-40, 40], [-40, 40], "--", color="#20c4db", lw=1.2,
            label="ideal: predicted = actual")
    ax.set(xlim=(-40, 40), ylim=(-500, 500),
           xlabel=r"Actual $d_0$ [$\mu$m]", ylabel=r"Kasa predicted $d_0$ [$\mu$m]")
    fig.colorbar(mesh, ax=ax, label="Tracks per bin (log scale)")
    ax.legend(loc="upper left", fontsize=9)
    mark_distance(ax, actual, predicted, (x_edges, y_edges, counts, norm))
    fig.suptitle(
        rf"Kasa $d_0$ prediction vs actual | true {pt_label} | "
        rf"$N={len(indices):,}$" "\n"
        rf"All cleaned outer hits ($r \geq {CUTOFF_CM:.1f}$ cm); {inside_circle:,} tracks within pink 100 $\mu$m circle",
        fontsize=12,
    )
    fig.savefig(heatmap_output, dpi=200)
    plt.close(fig)
    print(f"Saved {heatmap_output}")


def main():
    data = common.load_tracks()
    pt = np.abs(1.0 / data["truth"][:, 0])
    indices = np.flatnonzero(np.isfinite(pt) & (pt >= 0) & (pt < 30))
    plot_group(data, indices, r"$0 \leq p_T < 30$ GeV", "kasa_d0_pred_vs_actual_pt_0_30")


if __name__ == "__main__":
    main()
