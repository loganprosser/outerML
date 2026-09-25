"""Count all CSV hits by detector layer, keeping each layer in one bar."""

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
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
CSV_PATH = HERE.parent / "full_hits_output" / "full_hits_long.csv"
PLOT_PATH = HERE / "hits_by_detector_layer.png"
COUNTS_PATH = HERE / "hits_by_detector_layer.csv"


def main() -> None:
    frame = pd.read_csv(CSV_PATH, usecols=["subdet", "layer", "r"])
    groups = (
        frame.groupby(["subdet", "layer"], as_index=False)
        .agg(n_hits=("r", "size"), median_r_cm=("r", "median"))
        .sort_values("median_r_cm")
    )
    groups.to_csv(COUNTS_PATH, index=False)

    main_groups = groups[groups["subdet"].isin([1, 5])].copy()
    other_count = int(groups.loc[~groups["subdet"].isin([1, 5]), "n_hits"].sum())
    labels = [
        f"{'Pixel' if row.subdet == 1 else 'Outer'} {int(row.layer)}\n{row.median_r_cm:.1f} cm"
        for row in main_groups.itertuples()
    ]
    counts = main_groups["n_hits"].to_list()
    colors = ["#4b86a1" if code == 1 else "#cc8b4c" for code in main_groups["subdet"]]
    if other_count:
        labels.append("Other\nsubdet")
        counts.append(other_count)
        colors.append("#8c959d")

    positions = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    bars = ax.bar(positions, counts, color=colors, width=0.76)
    ax.bar_label(bars, labels=[f"{value:,}" for value in counts], padding=3, fontsize=9)
    ax.set(
        title="Hit counts by detector layer",
        xlabel="Detector layer (median transverse radius below label)",
        ylabel="Number of hits",
        ylim=(0, max(counts) * 1.13),
        xticks=positions,
        xticklabels=labels,
    )
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[
        Patch(facecolor="#4b86a1", label="Pixel (subdet 1)"),
        Patch(facecolor="#cc8b4c", label="Outer (subdet 5)"),
        Patch(facecolor="#8c959d", label="Other subdet"),
    ], frameon=False, loc="upper right")
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)
    print(f"Saved {PLOT_PATH} and {COUNTS_PATH}")
    print(f"Counted {sum(counts):,} hits; {other_count} in other subdetector codes")


if __name__ == "__main__":
    main()
