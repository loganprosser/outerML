"""Plot the number of CSV hit rows in each transverse-radius bin."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "outerml-csv-analysis-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
CSV_PATH = HERE.parent / "full_hits_output" / "full_hits_long.csv"
PLOT_PATH = HERE / "hits_by_transverse_radius.png"


def main() -> None:
    radius = pd.read_csv(CSV_PATH, usecols=["r"])["r"].to_numpy()
    if not np.isfinite(radius).all() or np.any(radius < 0):
        raise ValueError("Hit radii must be finite and nonnegative")
    edges = np.arange(0, np.ceil(radius.max() / 2) * 2 + 2, 2)
    counts, _ = np.histogram(radius, bins=edges)

    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    ax.bar(edges[:-1], counts, width=2, align="edge", color="#327e9a", edgecolor="white", linewidth=0.65)
    ax.set(
        title="Hit counts by transverse radius",
        xlabel="Transverse radius r = √(x² + y²) (cm)",
        ylabel="Number of hits",
        xlim=(0, edges[-1]), ylim=(0, counts.max() * 1.12),
    )
    ax.set_xticks(np.arange(0, edges[-1] + 1, 10))
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(0.99, 0.97, f"{len(radius):,} hits  •  2 cm bins", transform=ax.transAxes,
            ha="right", va="top", color="#425563")
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    peak = int(np.argmax(counts))
    print(f"Saved {PLOT_PATH}")
    print(f"Most populated bin: {edges[peak]:.0f}–{edges[peak + 1]:.0f} cm ({counts[peak]:,} hits)")


if __name__ == "__main__":
    main()
