"""Plots for the full-acceptance global-vs-specialist study.

Outputs to runs_full/plots/:
  1. d0 resolution vs |eta| per pT bin: FastFit vs global 256x128 (the
     headline "one net for the whole detector" figure).
  2. Global vs specialists per band (grouped bars, d0 RMSE).
  3. All-5-target improvement factor vs FastFit (global 256x128).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline import TARGET_COLS
from run_full_study import BANDS, RUNS_DIR

PLOTS = RUNS_DIR / "plots"
PT_LABELS = ("0-30", "30-65", "65-100", "100-135", ">=135")
PT_DISPLAY = ("0-30", "30-65", "65-100", "100-135", "$\\geq$135 GeV")

CM = {"fastfit": "#888888", "global": "#d62728", "spec": "#1f77b4"}
LBL = {"fastfit": "FastFit (LS)", "global": "Global 256x128 NN",
       "spec": "Specialist 256x128 NN"}


def load_res(name):
    p = RUNS_DIR / name / "d0_resolution_vs_eta.csv"
    return pd.read_csv(p) if p.exists() else None


def plot_global_resolution():
    """d0 resolution vs |eta| per pT bin: FastFit vs global 256x128 over 0-2.8."""
    fast = pd.read_csv(RUNS_DIR / "baselines" / "fastfit_d0_resolution_vs_eta.csv")
    glob = load_res("global_hetero_256x128")
    if glob is None:
        print("[skip] global resolution plot (model missing)")
        return
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
    for pt_i, ax in enumerate(axes):
        for df, key, color in ((fast, "fastfit", CM["fastfit"]),
                               (glob, "global", CM["global"])):
            sub = df[df.pt_label == PT_LABELS[pt_i]]
            if not len(sub):
                continue
            ax.plot(sub.abs_eta_low + 0.1, sub.sigma_um, "o-", ms=3, lw=1.2,
                    color=color, label=LBL[key])
            ax.fill_between(sub.abs_eta_low + 0.1, sub.bootstrap_16_um,
                            sub.bootstrap_84_um, alpha=0.2, color=color, lw=0)
        ax.set_title(PT_DISPLAY[pt_i], fontsize=9)
        ax.set_xlabel("|$\\eta$|", fontsize=8)
        ax.set_yscale("log")
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("d$_0$ resolution [$\\mu$m]", fontsize=8)
    axes[0].legend(fontsize=7)
    fig.suptitle("d$_0$ resolution vs |$\\eta$| — full acceptance, "
                 "single global 256x128 NN vs FastFit", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS / "full_resolution_vs_eta.png", dpi=200)
    plt.close(fig)
    print("[plot] full_resolution_vs_eta.png")


def plot_global_vs_specialists():
    """Grouped bars: d0 RMSE per band, FastFit vs global vs specialist."""
    df = pd.read_csv(RUNS_DIR / "all_targets_per_band.csv")
    bands = list(BANDS)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.27
    xs = np.arange(len(bands))
    for k, (model, key) in enumerate([
            ("fastfit", "fastfit"),
            ("global_hetero_256x128", "global"),
    ]):
        vals = [df[(df.model == model) & (df.band == b)].pca_dxy.iloc[0] for b in bands]
        ax.bar(xs + (k - 1) * width, vals, width, color=CM[key], label=LBL[key])
    # specialist bars: each band's own specialist evaluated on that band
    vals = [df[(df.model == f"{b}_hetero_256x128") & (df.band == b)].pca_dxy.iloc[0]
            for b in bands]
    ax.bar(xs + width, vals, width, color=CM["spec"], label=LBL["spec"])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b}\n({lo}-{hi})" for b, (lo, hi) in BANDS.items()], fontsize=8)
    ax.set_ylabel("d$_0$ RMSE [$\\mu$m]", fontsize=9)
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title("Global vs $\\eta$-specialist NNs (256x128 hetero), shared holdout",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS / "global_vs_specialists.png", dpi=200)
    plt.close(fig)
    print("[plot] global_vs_specialists.png")


def plot_target_improvement():
    """Improvement factor vs FastFit for all 5 targets, per band (global 256x128)."""
    df = pd.read_csv(RUNS_DIR / "all_targets_per_band.csv")
    bands = ["barrel", "transition", "endcap"]
    nice = {"pca_c": "$c$ (x$10^{-3}$)", "pca_eta": "$\\eta$ (x$10^{-3}$)",
            "pca_phi": "$\\phi$ [mrad]", "pca_dxy": "d$_0$ [$\\mu$m]",
            "pca_dz": "z$_0$ [mm]"}
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.0))
    for i, t in enumerate(TARGET_COLS):
        ax = axes[i]
        xs = np.arange(len(bands))
        for k, (model, color) in enumerate([("fastfit", CM["fastfit"]),
                                            ("global_hetero_256x128", CM["global"])]):
            vals = [df[(df.model == model) & (df.band == b)][t].iloc[0] for b in bands]
            ax.bar(xs + (k - 0.5) * 0.38, vals, 0.38, color=color,
                   label="FastFit" if k == 0 else "Global NN")
        ax.set_xticks(xs)
        ax.set_xticklabels(["barrel", "trans.", "endcap"], fontsize=7)
        ax.set_title(nice[t], fontsize=9)
        ax.tick_params(labelsize=7)
        if t in ("pca_dxy", "pca_dz"):
            ax.set_yscale("log")
    axes[0].set_ylabel("RMSE", fontsize=8)
    axes[-1].legend(fontsize=7)
    fig.suptitle("All 5 track parameters: FastFit vs global 256x128 NN, per $\\eta$ band",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS / "all_targets_per_band.png", dpi=200)
    plt.close(fig)
    print("[plot] all_targets_per_band.png")


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_global_resolution()
    plot_global_vs_specialists()
    plot_target_improvement()
