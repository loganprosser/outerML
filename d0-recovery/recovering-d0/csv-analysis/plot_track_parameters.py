"""Plot one entry per simulated track for the five PCA targets and pT."""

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
PLOT_PATH = HERE / "track_parameter_histograms.png"


def main() -> None:
    columns = ["event", "sim_idx", "sim_pt", "pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
    tracks = pd.read_csv(CSV_PATH, usecols=columns).drop_duplicates(["event", "sim_idx"])

    panels = [
        ("sim_pt", "Simulated transverse momentum", "$p_T$ (GeV)", np.arange(0, 211, 10), 1),
        ("pca_c", "Signed inverse transverse momentum", "$q/p_T$ (GeV$^{-1}$)", np.arange(-0.56, 0.561, 0.02), 1),
        ("pca_eta", "PCA pseudorapidity", "$\\eta$", np.linspace(-0.9, 0.9, 19), 1),
        ("pca_phi", "PCA azimuth", "$\\phi$ (rad)", np.linspace(-np.pi, np.pi, 25), 1),
        ("pca_dxy", "Transverse impact parameter", "$d_0$ ($\\mu$m)", np.arange(-40, 42, 2), 10_000),
        ("pca_dz", "Longitudinal impact parameter", "$z_0$ (cm)", np.arange(-17, 18, 1), 1),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (column, title, xlabel, bins, scale) in zip(axes.flat, panels):
        values = tracks[column].to_numpy() * scale
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in {column}")
        if values.min() < bins[0] or values.max() > bins[-1]:
            raise ValueError(f"{column} extends outside the configured histogram range")
        ax.hist(values, bins=bins, color="#327e9a", edgecolor="white", linewidth=0.65)
        ax.set(title=title, xlabel=xlabel, ylabel="Tracks", xlim=(bins[0], bins[-1]))
        ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
        ax.set_axisbelow(True)

    fig.suptitle(f"Simulated track parameter distributions · {len(tracks):,} unique tracks", fontsize=16)
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)
    print(f"Saved {PLOT_PATH} from {len(tracks):,} unique tracks")


if __name__ == "__main__":
    main()
