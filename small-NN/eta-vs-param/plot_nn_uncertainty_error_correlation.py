"""Per-track NN predicted d0 sigma versus observed absolute error by true pT.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python small-NN/eta-vs-param/plot_nn_uncertainty_error_correlation.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from paired_nn_tracks import load_nn_uncertainty_sample

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "plots/nn_predicted_sigma_vs_observed_abs_d0_error_by_pt.png"
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
MARKERS = ("o", "s", "^", "D", "P")


def main():
    pt, _, residual, sigma = load_nn_uncertainty_sample()
    absolute_error = np.abs(residual)
    finite = np.isfinite(pt) & np.isfinite(absolute_error) & np.isfinite(sigma) & (sigma > 0)
    if not finite.all():
        raise ValueError("Nonfinite or nonpositive values in paired NN validation archive")
    overall_rho = spearmanr(sigma, absolute_error).statistic
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for (lo, hi), color in zip(zip(PT_EDGES[:-1], PT_EDGES[1:]), COLORS):
        selected = (pt >= lo) & (pt < hi)
        rho = spearmanr(sigma[selected], absolute_error[selected]).statistic
        pt_label = f"≥{lo:g} GeV" if np.isinf(hi) else f"{lo:g}–{hi:g} GeV"
        ax.scatter(sigma[selected], absolute_error[selected], s=10, color=color,
                   alpha=0.34, edgecolors="none", rasterized=True,
                   label=rf"$p_T$ {pt_label} · $N={selected.sum()}$, $\rho={rho:.3f}$")
    guide = np.geomspace(0.02, 200, 100)
    ax.plot(guide, guide, "k--", linewidth=1.2,
            label=r"$|d_0^{pred}-d_0^{true}|=\sigma_{pred}$ guide")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.02, 200)
    ax.set_ylim(0.005, 300)
    ax.set_xlabel(r"NN predicted per-track $\sigma_{d_0}$ [$\mu$m]")
    ax.set_ylabel(r"Observed per-track $|d_0^{pred}-d_0^{true}|$ [$\mu$m]")
    ax.set_title(rf"NN uncertainty versus observed $d_0$ error · $N={len(pt):,}$ · overall Spearman $\rho={overall_rho:.3f}$")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", linestyle=":", color="0.84")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, markerscale=2)
    ax.text(0.98, 0.04,
            "A track has one observed error, not an observable true σ; colors show true $p_T$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="0.35")
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=240)
    plt.close(fig)
    print(OUTPUT)
    print(f"Overall Spearman rho = {overall_rho:.4f}")


if __name__ == "__main__":
    main()
