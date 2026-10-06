"""Plots for the XGBoost size/hybrid study -> xgb_study/plots/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
PLOTS = Path(__file__).resolve().parent / "plots"


def bands(name):
    import json
    d = json.loads((RESULTS / f"{name}.json").read_text())
    return {r["band"]: r["pca_dxy_rmse"] * 1e4 for r in d["band_table"]}


def fastfit_bands():
    import json
    d = json.loads((RESULTS / "baselines.json").read_text())
    return {r["band"]: r["pca_dxy_rmse"] * 1e4 for r in d["band_table"]}


def plot_xgb_size():
    """XGB size sweep: d0 RMSE vs leaves, with the NN as a reference line."""
    import json
    pts = []
    for f in RESULTS.glob("sweep_*.json"):
        d = json.loads(f.read_text())
        overall = next(r["pca_dxy_rmse"] * 1e4 for r in d["band_table"]
                       if r["band"] == "overall")
        pts.append((d["n_leaves"], overall, d["max_depth"]))
    pts.sort()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for depth in sorted({p[2] for p in pts}):
        sub = [(l, o) for l, o, dep in pts if dep == depth]
        ax.plot([s[0] for s in sub], [s[1] for s in sub], "o-", ms=3, lw=1,
                label=f"depth {depth}")
    nn = bands("nn_reference")["overall"]
    ax.axhline(nn, color="#d62728", ls="--", lw=1.2, label="NN 256x128 (43k params)")
    ax.axhline(8.9, color="#888888", ls=":", lw=1, label="zero predictor ($\\sim$9um)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("total leaves (5 boosters)", fontsize=9)
    ax.set_ylabel("d$_0$ RMSE [$\\mu$m]", fontsize=9)
    ax.set_title("Plain XGBoost plateaus ~52$\\mu$m regardless of size", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "xgb_size.png", dpi=200)
    plt.close(fig)
    print("[plot] xgb_size.png")


def plot_hybrid_size():
    import json
    pts = []
    for f in RESULTS.glob("hybridA_d*_t*.json"):
        d = json.loads(f.read_text())
        overall = next(r["pca_dxy_rmse"] * 1e4 for r in d["band_table"]
                       if r["band"] == "overall")
        pts.append((d["n_leaves"], overall, d["max_depth"]))
    pts.sort()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for depth in sorted({p[2] for p in pts}):
        sub = [(l, o) for l, o, dep in pts if dep == depth]
        ax.plot([s[0] for s in sub], [s[1] for s in sub], "o-", ms=3, lw=1,
                label=f"depth {depth}")
    nn = bands("nn_reference")["overall"]
    ax.axhline(nn, color="#d62728", ls="--", lw=1.2, label="plain NN")
    hy = bands("hybridA_350_5")["overall"] if (RESULTS / "hybridA_350_5.json").exists() else None
    ax.set_xscale("log")
    ax.set_xlabel("total leaves (5 boosters, on top of NN)", fontsize=9)
    ax.set_ylabel("d$_0$ RMSE [$\\mu$m]", fontsize=9)
    ax.set_title("Hybrid A (XGB boosts the NN's leftover): flat at NN+0.7um", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "hybrid_size.png", dpi=200)
    plt.close(fig)
    print("[plot] hybrid_size.png")


def plot_bars():
    import json
    names = [("fastfit", "FastFit"), ("nn_reference", "NN 256x128"),
             ("sweep_d5_t700", "XGB 700@5"), ("hybridB_700_5", "Hybrid B (calib.)"),
             ("hybridA_d5_t350", "Hybrid A (NN+XGB)")]
    labels = [n[1] for n in names]
    overall = [(fastfit_bands() if n[0] == "fastfit" else bands(n[0]))["overall"]
               for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    colors = ["#888888", "#d62728", "#1f77b4", "#9467bd", "#2ca02c"]
    axes[0].barh(range(len(overall)), overall, color=colors)
    axes[0].set_yticks(range(len(overall))); axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("d$_0$ RMSE [$\\mu$m] (shared holdout)", fontsize=8)
    axes[0].set_title("Good seed", fontsize=9)
    axes[1].barh(range(3),
                 [bands("nn_seed1337")["overall"],
                  bands("badseed1337_hybridA_350_5")["overall"],
                  bands("badseed2024_hybridA_350_5")["overall"]],
                 color=["#d62728", "#2ca02c", "#2ca02c"])
    axes[1].set_yticks(range(3))
    axes[1].set_yticklabels(["plain NN\n(seed 1337/2024: 56.5/67.3)",
                             "hybrid on\nbad-seed NN 1337",
                             "hybrid on\nbad-seed NN 2024"], fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("d$_0$ RMSE [$\\mu$m]", fontsize=8)
    axes[1].set_title("Hybrid inherits the NN's seed luck", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "method_bars.png", dpi=200)
    plt.close(fig)
    print("[plot] method_bars.png")


if __name__ == "__main__":
    PLOTS.mkdir(exist_ok=True)
    import json
    plot_xgb_size()
    plot_hybrid_size()
    plot_bars()
