"""Paired outer-only d0 residual-width figures for the NN and Codex studies.

Run with the Codex environment from the outerML directory:
  MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python small-NN/eta-vs-param/plot_strict_d0_resolution.py
The two studies have different validation samples and are never mixed in a panel.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CODEX = HERE.parents[1] / "d0-recovery" / "codex"
sys.path.insert(0, str(HERE))
from paired_nn_tracks import load_paired_tracks

ETA_EDGES = np.arange(0, 0.901, 0.1)
PT_EDGES = (0, 20, 60, 120, np.inf)
COLORS = ("#3976aa", "#db8c32", "#509267", "#a95778")
MIN_TRACKS = 20


def load_codex():
    with np.load(CODEX / "data/train_val_split.npz") as split:
        val_idx = split["val_idx"]
    with np.load(CODEX / "data/tracks.npz") as tracks:
        truth = tracks["truth"][val_idx]
    with np.load(CODEX / "results/outer_only_circle_method_predictions.npz") as circle:
        circle_truth = circle["truth_dxy"] * 1e4
        kasa = circle["kasa_circle"] * 1e4
        orthogonal = circle["orthogonal_circle"] * 1e4
    with np.load(CODEX / "results/all_triplets_outer_dxy_predictions.npz") as tree:
        tree_truth = tree["truth_dxy_um"]
        triplets = tree["xgboost_all_distinct_triplets"]
    with np.load(CODEX / "results/kalman_feature_xgboost_predictions.npz") as best:
        best_truth = best["truth_dxy_um"]
        best_pt = best["true_pt_gev"]
        xgb_best = best["all_triplets_plus_all_kalman_features"]
    y = truth[:, 3] * 1e4
    pt = np.abs(1 / truth[:, 0])
    if not (np.array_equal(y, circle_truth) and np.array_equal(y, tree_truth)
            and np.array_equal(y, best_truth) and np.allclose(pt, best_pt)):
        raise ValueError("Codex prediction archives are not on the same truth rows")
    return np.abs(truth[:, 1]), pt, y, {
        "Kasa circle": kasa,
        "Orthogonal circle": orthogonal,
        "XGBoost · triplet circles": triplets,
        "XGBoost · triplets + updates": xgb_best,
    }


def width(y, prediction, selected):
    error = (prediction - y)[selected]
    error = error[np.isfinite(error)]
    return float(np.std(error, ddof=1)) if len(error) >= MIN_TRACKS else np.nan


def curve(eta, pt, y, prediction, pt_interval=None):
    centers, values, counts = [], [], []
    for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
        selected = (eta >= lo) & (eta < hi)
        if pt_interval is not None:
            selected &= (pt >= pt_interval[0]) & (pt < pt_interval[1])
        centers.append((lo + hi) / 2)
        counts.append(int(selected.sum()))
        values.append(width(y, prediction, selected))
    return np.asarray(centers), np.asarray(values), np.asarray(counts)


def pt_label(lo, hi):
    return f"≥{lo:g} GeV" if np.isinf(hi) else f"{lo:g}–{hi:g} GeV"


def style(ax):
    ax.set(xlim=(0, 0.9), xlabel=r"True $|\eta|$",
           ylabel=r"SD of $(d_0^{pred}-d_0^{true})$ [$\mu$m]")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(0, 1, 0.2))
    ax.grid(alpha=0.22, which="both")


def panels(path, eta, pt, y, methods, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (name, prediction) in zip(axes.flat, methods.items()):
        for (lo, hi), color in zip(zip(PT_EDGES[:-1], PT_EDGES[1:]), COLORS):
            x, z, counts = curve(eta, pt, y, prediction, (lo, hi))
            ax.plot(x, z, "o-", lw=1.7, ms=3.5, color=color,
                    label=pt_label(lo, hi))
        x, zero, _ = curve(eta, pt, y, np.zeros_like(y))
        ax.plot(x, zero, linestyle=":", color="0.35", lw=1.6,
                label=r"Predict $d_0=0$ · all $p_T$")
        ax.set_title(name, loc="left", weight="bold")
        style(ax)
    axes[0, 0].legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.suptitle("Outer tracker  |  empirical $d_0$ resolution vs $|\\eta|$\n" + subtitle,
                 fontsize=14)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def inclusive(path, eta, pt, y, methods):
    fig, ax = plt.subplots(figsize=(9.4, 5.8), layout="constrained")
    colors = ("#3976aa", "#db8c32", "#a95778", "0.35")
    for (name, prediction), color in zip(methods.items(), colors):
        x, z, counts = curve(eta, pt, y, prediction)
        ax.plot(x, z, "o-", ms=4, lw=2, color=color, label=name)
    style(ax)
    ax.legend(loc="upper left", framealpha=0.95)
    ax.set_title("Outer tracker  |  all 4,562 held-out tracks\n"
                 "Same tracks in every curve · 0.1-wide $|\\eta|$ bins · ≥20 tracks/bin",
                 loc="left")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def main():
    nn = load_paired_tracks()
    eta = nn.abs_true_eta.to_numpy()
    pt = nn.true_pt_gev.to_numpy()
    y = nn.true_d0_cm.to_numpy() * 1e4
    nn_methods = {
        "FastFit circle": nn.circle_d0_cm.to_numpy() * 1e4,
        "Residual NN": nn.nn_d0_cm.to_numpy() * 1e4,
    }
    # Two deliberately empty panels would waste space in the NN figure.
    nn_path = HERE / "plots/strict_outer_nn_resolution_vs_eta.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (name, prediction) in zip(axes, nn_methods.items()):
        for (lo, hi), color in zip(zip(PT_EDGES[:-1], PT_EDGES[1:]), COLORS):
            x, z, _ = curve(eta, pt, y, prediction, (lo, hi))
            ax.plot(x, z, "o-", lw=1.7, ms=3.5, color=color, label=pt_label(lo, hi))
        x, zero, _ = curve(eta, pt, y, np.zeros_like(y))
        ax.plot(x, zero, ":", color="0.35", lw=1.6, label=r"Predict $d_0=0$ · all $p_T$")
        ax.set_title(name, loc="left", weight="bold")
        style(ax)
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.suptitle("Outer tracker  |  same 4,502 NN validation tracks\n"
                 "Empirical $d_0$ residual width · 0.1-wide $|\\eta|$ bins · ≥20 tracks/bin",
                 fontsize=14)
    fig.savefig(nn_path, dpi=190)
    plt.close(fig)

    eta, pt, y, methods = load_codex()
    panels(CODEX / "plots/strict_codex_tree_methods.png", eta, pt, y, methods,
           "Same 4,562 event-held-out tracks · 0.1-wide $|\\eta|$ bins · ≥20 tracks/bin")
    inclusive(CODEX / "plots/strict_codex_all_tracks.png", eta, pt, y, {
        "Kasa circle": methods["Kasa circle"],
        "Orthogonal circle": methods["Orthogonal circle"],
        "Best XGBoost": methods["XGBoost · triplets + updates"],
        r"Predict $d_0=0$": np.zeros_like(y),
    })
    print(nn_path)
    for name, prediction in nn_methods.items():
        print(f"NN sample {name}: n={len(nn)}, width={np.std(prediction-nn.true_d0_cm.to_numpy()*1e4,ddof=1):.3f} um")
    for name, prediction in methods.items():
        print(f"Codex {name}: width={np.std(prediction-y,ddof=1):.3f} um")


if __name__ == "__main__":
    main()
