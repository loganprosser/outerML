"""Add 3D hit radius and plot one energy entry per simulated muon track.

The CSV contains simulated hit positions and simulated muon kinematics, but
no per-hit deposited energy. Re-running this script leaves an existing r_3d
column alone and refreshes the plot.
"""

from __future__ import annotations

import csv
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
PLOT_PATH = HERE / "hit_energy_histogram.png"
MUON_MASS_GEV = 0.1056583755


def add_3d_radius() -> None:
    with CSV_PATH.open(newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
    if "r_3d" in header:
        return
    if not {"r", "z"}.issubset(header):
        raise ValueError("CSV must contain r and z columns")

    radius_index, z_index = header.index("r"), header.index("z")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", dir=CSV_PATH.parent, prefix=".full_hits_long-", suffix=".csv", delete=False
        ) as target:
            temporary_path = Path(target.name)
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow([*header, "r_3d"])
            with CSV_PATH.open(newline="") as source:
                reader = csv.reader(source)
                next(reader)
                for row in reader:
                    radius_3d = np.hypot(float(row[radius_index]), float(row[z_index]))
                    writer.writerow([*row, format(radius_3d, ".17g")])
        os.replace(temporary_path, CSV_PATH)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def plot_energy_distribution() -> None:
    # The CSV repeats muon kinematics for every hit, so count each track once.
    frame = pd.read_csv(CSV_PATH, usecols=["event", "sim_idx", "sim_pt", "sim_eta"])
    tracks = frame.drop_duplicates(["event", "sim_idx"])
    energy = np.hypot(
        tracks["sim_pt"].to_numpy() * np.cosh(tracks["sim_eta"].to_numpy()),
        MUON_MASS_GEV,
    )
    energy_edges = np.arange(0, 211, 10)  # 10 GeV bins, covering the full sample
    energy_counts, _ = np.histogram(energy, bins=energy_edges)

    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    ax.bar(
        energy_edges[:-1], energy_counts, width=np.diff(energy_edges), align="edge",
        color="#327e9a", edgecolor="white", linewidth=1.2,
    )
    ax.set(
        xlabel="Simulated muon energy (GeV)", ylabel="Number of tracks",
        title="Simulated muon energy distribution",
        xlim=(0, 200), ylim=(0, max(energy_counts) * 1.12),
    )
    ax.set_xticks(np.arange(0, 201, 20))
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(
        0.99, 0.97, f"{len(tracks):,} tracks  •  10 GeV bins",
        transform=ax.transAxes, ha="right", va="top", color="#425563",
    )
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    peak_bin = int(np.argmax(energy_counts))
    print(f"Updated CSV: {CSV_PATH}")
    print(f"Plot: {PLOT_PATH}")
    print(f"Most populated energy bin: {energy_edges[peak_bin]:.0f}–"
          f"{energy_edges[peak_bin + 1]:.0f} GeV ({energy_counts[peak_bin]:,} tracks)")


if __name__ == "__main__":
    add_3d_radius()
    plot_energy_distribution()
