"""Compare the residual NN's predicted d0 sigma with its held-out errors.

Run from outerML with:
  MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python eta-vs-param/plot_nn_d0_sigma_vs_eta.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_nn_tracks import load_paired_tracks

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent.parent / "SimToRecoDL/fastfitcompare/plots/paired_validation_predictions.npz"
OUTPUT = HERE / "plots/nn_d0_predicted_sigma_vs_eta.png"
ETA_EDGES = np.arange(0, 0.901, 0.1)
PT_EDGES = (0, 20, 60, 120, np.inf)
COLORS = ("#3976aa", "#db8c32", "#509267", "#a95778")
MIN_TRACKS = 20


def load():
    tracks = load_paired_tracks()
    with np.load(ARCHIVE) as saved:
        if saved["target_cols"].tolist()[3] != "pca_dxy":
            raise ValueError("Unexpected d0 target column")
        if (not np.allclose(saved["y_true"][:, 3], tracks.true_d0_cm, rtol=0, atol=1e-8)
                or not np.allclose(saved["y_nn"][:, 3], tracks.nn_d0_cm, rtol=0, atol=1e-8)):
            raise ValueError("Sigma archive does not match the paired NN tracks")
        sigma = saved["y_sigma"][:, 3].astype(float) * 1e4
    if len(sigma) != len(tracks) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Missing, nonfinite, or nonpositive predicted sigma")
    truth = tracks.true_d0_cm.to_numpy(dtype=float) * 1e4
    pred = tracks.nn_d0_cm.to_numpy(dtype=float) * 1e4
    return tracks.abs_true_eta.to_numpy(), tracks.true_pt_gev.to_numpy(), truth, pred, sigma


def binned(eta, pt, truth, pred, sigma, pt_lo, pt_hi):
    rows = []
    for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
        selected = ((eta >= lo) & (eta < hi) & (pt >= pt_lo) & (pt < pt_hi))
        n = int(selected.sum())
        if n < MIN_TRACKS:
            rows.append(((lo + hi) / 2, np.nan, np.nan, np.nan, np.nan, n))
            continue
        error = pred[selected] - truth[selected]
        predicted_rms_sigma = np.sqrt(np.mean(sigma[selected] ** 2))
        observed_rmse = np.sqrt(np.mean(error ** 2))
        zero_rmse = np.sqrt(np.mean(truth[selected] ** 2))
        coverage = np.mean(np.abs(error) <= sigma[selected])
        rows.append(((lo + hi) / 2, predicted_rms_sigma, observed_rmse,
                     zero_rmse, coverage, n))
    return np.asarray(rows)


def main():
    eta, pt, truth, pred, sigma = load()
    fig, (ax, ratio_ax) = plt.subplots(1, 2, figsize=(12.5, 5.2),
                                       layout="constrained")
    for (lo, hi), color in zip(zip(PT_EDGES[:-1], PT_EDGES[1:]), COLORS):
        values = binned(eta, pt, truth, pred, sigma, lo, hi)
        x, predicted, observed = values[:, 0], values[:, 1], values[:, 2]
        label = f"≥{lo:g} GeV" if np.isinf(hi) else f"{lo:g}–{hi:g} GeV"
        ax.plot(x, predicted, "o-", color=color, lw=1.8, ms=3.5, label=label)
        ax.plot(x, observed, "s--", color=color, lw=1.5, ms=3, alpha=0.85)
        ratio_ax.plot(x, observed / predicted, "o-", color=color, lw=1.8,
                      ms=3.5, label=label)
    all_pt = binned(eta, pt, truth, pred, sigma, 0, np.inf)
    ax.plot(all_pt[:, 0], all_pt[:, 3], color="0.35", linestyle=":", lw=1.9,
            label=r"$d_0=0$ RMSE · all $p_T$")
    ax.set(xlabel=r"True $|\eta|$", ylabel=r"$d_0$ scale [$\mu$m]",
           title="Solid: predicted σ   ·   dashed: NN RMSE")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)
    ratio_ax.axhline(1, color="0.35", linestyle=":", lw=1.4)
    ratio_ax.set(xlabel=r"True $|\eta|$",
                 ylabel=r"NN RMSE / $\sqrt{\langle\sigma_{d_0}^2\rangle}$",
                 title="Calibration ratio · 1 means matched scale")
    for panel in (ax, ratio_ax):
        panel.set_xlim(0, 0.9)
        panel.set_xticks(np.arange(0, 1, 0.2))
        panel.grid(alpha=0.22, which="both")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    fig.suptitle("Outer tracker  |  same 4,502 held-out NN tracks\n"
                 "0.1-wide $|\\eta|$ bins · ≥20 tracks/bin · colors show true $p_T$",
                 fontsize=14)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=190)
    plt.close(fig)
    error = pred - truth
    print(OUTPUT)
    print(f"RMS predicted sigma: {np.sqrt(np.mean(sigma**2)):.3f} um")
    print(f"NN RMSE: {np.sqrt(np.mean(error**2)):.3f} um")
    print(f"NN 1-sigma coverage: {np.mean(np.abs(error) <= sigma):.4f}")
    print(f"Zero RMSE: {np.sqrt(np.mean(truth**2)):.3f} um")


if __name__ == "__main__":
    main()
