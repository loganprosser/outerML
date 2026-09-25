"""Regenerate the csv-analysis distribution plots for the TTbar survey CSVs."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ttbar-csv-analysis-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SURVEY = HERE.parent
HIT_DIR = SURVEY / "full_hits_by_file"
BLUE = "#327e9a"
TEAL = "#4b86a1"
ORANGE = "#cc8b4c"
MUON_MASS_GEV = 0.1056583755


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    hit_files = sorted(HIT_DIR.glob("*.csv"))
    if not hit_files:
        raise FileNotFoundError(f"No survey hit CSVs found in {HIT_DIR}")
    hits = pd.concat((pd.read_csv(path) for path in hit_files), ignore_index=True)
    needed = {"file", "event", "sim_idx", "sim_pt", "sim_eta", "pca_c", "pca_eta",
              "pca_phi", "pca_dxy", "pca_dz", "x", "y", "z", "r", "subdet", "layer"}
    missing = needed.difference(hits.columns)
    if missing:
        raise ValueError(f"Survey hit CSVs are missing columns: {sorted(missing)}")
    tracks = hits.drop_duplicates(["file", "event", "sim_idx"]).copy()
    return hits, tracks


def plot_energy(tracks: pd.DataFrame) -> None:
    energy = np.hypot(tracks.sim_pt.to_numpy() * np.cosh(tracks.sim_eta.to_numpy()), MUON_MASS_GEV)
    upper = max(5, int(np.ceil(np.max(energy) / 5) * 5))
    edges = np.arange(0, upper + 5, 5)
    counts, _ = np.histogram(energy, bins=edges)
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=BLUE,
           edgecolor="white", linewidth=1.0)
    ax.set(xlabel="Simulated muon energy (GeV)", ylabel="Number of tracks",
           title="Simulated muon energy distribution", xlim=(0, upper),
           ylim=(0, max(1, counts.max()) * 1.12))
    ax.set_xticks(np.arange(0, upper + 1, 10 if upper > 60 else 5))
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(0.99, 0.97, f"{len(tracks):,} unique tracks  •  5 GeV bins",
            transform=ax.transAxes, ha="right", va="top", color="#425563")
    fig.savefig(HERE / "hit_energy_histogram.png", dpi=180)
    plt.close(fig)


def plot_track_parameters(tracks: pd.DataFrame) -> None:
    pt = tracks.sim_pt.to_numpy()
    pt_edges = np.arange(0, np.ceil(pt.max() / 5) * 5 + 5, 5)
    c = tracks.pca_c.to_numpy()
    c_edges = np.linspace(min(c.min(), -0.56), max(c.max(), 0.56), 57)
    eta_edges = np.linspace(-0.9, 0.9, 19)
    phi_edges = np.linspace(-np.pi, np.pi, 25)
    dxy = tracks.pca_dxy.to_numpy() * 10_000
    dxy_extent = np.ceil(np.max(np.abs(dxy)) / 10_000) * 10_000
    dxy_edges = np.linspace(-dxy_extent, dxy_extent, 81)
    dz = tracks.pca_dz.to_numpy()
    dz_extent = max(1, np.ceil(np.max(np.abs(dz))))
    dz_edges = np.linspace(-dz_extent, dz_extent, 41)
    panels = [
        (pt, "Simulated transverse momentum", "$p_T$ (GeV)", pt_edges),
        (c, "Signed inverse transverse momentum", "$q/p_T$ (GeV$^{-1}$)", c_edges),
        (tracks.pca_eta.to_numpy(), "PCA pseudorapidity", "$\\eta$", eta_edges),
        (tracks.pca_phi.to_numpy(), "PCA azimuth", "$\\phi$ (rad)", phi_edges),
        (dxy, "Transverse impact parameter", "$d_0$ ($\\mu$m)", dxy_edges),
        (dz, "Longitudinal impact parameter", "$z_0$ (cm)", dz_edges),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (values, title, xlabel, bins) in zip(axes.flat, panels):
        ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.65)
        ax.set(title=title, xlabel=xlabel, ylabel="Tracks", xlim=(bins[0], bins[-1]))
        ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"Simulated track parameter distributions · {len(tracks):,} unique tracks", fontsize=16)
    fig.savefig(HERE / "track_parameter_histograms.png", dpi=180)
    plt.close(fig)


def plot_hits_by_layer(hits: pd.DataFrame) -> None:
    groups = (hits.groupby(["subdet", "layer"], as_index=False)
              .agg(n_hits=("r", "size"), median_r_cm=("r", "median"))
              .sort_values("median_r_cm"))
    groups.to_csv(HERE / "hits_by_detector_layer.csv", index=False)
    main = groups[groups.subdet.isin([1, 2, 5])]
    other_count = int(groups.loc[~groups.subdet.isin([1, 2, 5]), "n_hits"].sum())
    labels = [f"{'Pixel' if row.subdet in (1, 2) else 'Outer'} {int(row.layer)}\n{row.median_r_cm:.1f} cm"
              for row in main.itertuples()]
    counts = main.n_hits.astype(int).tolist()
    colors = [TEAL if code in (1, 2) else ORANGE for code in main.subdet]
    if other_count:
        labels.append("Other\nsubdet")
        counts.append(other_count)
        colors.append("#8c959d")
    pos = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    bars = ax.bar(pos, counts, color=colors, width=0.76)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts], padding=3, fontsize=9)
    ax.set(title="Hit counts by detector layer",
           xlabel="Detector layer (median transverse radius below label)",
           ylabel="Number of hits", ylim=(0, max(counts) * 1.13), xticks=pos, xticklabels=labels)
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=TEAL, label="Pixel (subdet 1/2)"),
                       Patch(facecolor=ORANGE, label="Outer (subdet 5)"),
                       Patch(facecolor="#8c959d", label="Other subdet")],
              frameon=False, loc="upper right")
    fig.savefig(HERE / "hits_by_detector_layer.png", dpi=180)
    plt.close(fig)


def plot_hits_by_radius(hits: pd.DataFrame) -> None:
    radius = hits.r.to_numpy()
    if not np.isfinite(radius).all() or np.any(radius < 0):
        raise ValueError("Hit radii must be finite and nonnegative")
    edges = np.arange(0, np.ceil(radius.max() / 2) * 2 + 2, 2)
    counts, _ = np.histogram(radius, bins=edges)
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    ax.bar(edges[:-1], counts, width=2, align="edge", color=BLUE,
           edgecolor="white", linewidth=0.65)
    ax.set(title="Hit counts by transverse radius",
           xlabel="Transverse radius r = √(x² + y²) (cm)", ylabel="Number of hits",
           xlim=(0, edges[-1]), ylim=(0, max(1, counts.max()) * 1.12))
    ax.set_xticks(np.arange(0, edges[-1] + 1, 10))
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(0.99, 0.97, f"{len(radius):,} hits  •  2 cm bins", transform=ax.transAxes,
            ha="right", va="top", color="#425563")
    fig.savefig(HERE / "hits_by_transverse_radius.png", dpi=180)
    plt.close(fig)


def plot_radius_2d_vs_3d(hits: pd.DataFrame) -> None:
    r2 = hits.r.to_numpy()
    r3 = hits.r_3d.to_numpy()
    if not (np.isfinite(r2).all() and np.isfinite(r3).all()) or np.any(r2 < 0) or np.any(r3 < 0):
        raise ValueError("Hit radii must be finite and nonnegative")
    maximum = max(r2.max(), r3.max())
    edges = np.arange(0, np.ceil(maximum / 2) * 2 + 2, 2)
    fig, ax = plt.subplots(figsize=(10, 5.6), constrained_layout=True)
    ax.hist(r2, bins=edges, histtype="step", linewidth=2, color=TEAL,
            label="2D transverse radius (r)")
    ax.hist(r3, bins=edges, histtype="step", linewidth=2, color=ORANGE,
            label="3D radius (r₃D)")
    ax.set(title="Hit counts by radius", xlabel="Radius (cm), 2 cm bins", ylabel="Number of hits")
    ax.yaxis.grid(True, color="#d9e0e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(HERE / "hits_by_2d_and_3d_radius.svg", format="svg")
    plt.close(fig)


def main() -> None:
    hits, tracks = load_data()
    if "r_3d" not in hits.columns:
        hits["r_3d"] = np.hypot(hits.r.to_numpy(), hits.z.to_numpy())
    plot_energy(tracks)
    plot_track_parameters(tracks)
    plot_hits_by_layer(hits)
    plot_hits_by_radius(hits)
    plot_radius_2d_vs_3d(hits)
    print(f"Analyzed {len(hits):,} hit rows and {len(tracks):,} unique hit-associated tracks")
    print(f"Plots and layer counts saved in {HERE}")


if __name__ == "__main__":
    main()
