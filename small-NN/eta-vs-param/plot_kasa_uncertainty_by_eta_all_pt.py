"""Kasa empirical d0 resolution in the NN five-pT, 0.1-|eta| bins."""

from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_nn_uncertainty_by_eta_all_pt import ETA_EDGES, BOOTSTRAPS, MIN_TRACKS, label
from plot_nn_uncertainty_error_correlation import PT_EDGES, COLORS, MARKERS

HERE = Path(__file__).resolve().parent
CODEX = HERE.parents[1] / "d0-recovery" / "codex"
sys.path.insert(0, str(CODEX / "scripts"))
import common
from helix_fit import FitError, algebraic_seed

CUTOFF_CM = 19.499369487691943
OUTPUT = HERE / "plots/kasa_measured_residual_sigma_vs_eta_all_pt.png"
CSV_OUTPUT = HERE / "kasa_measured_residual_sigma_vs_eta_all_pt.csv"


def main():
    data = common.load_tracks()
    truth = data["truth"]
    pt = np.abs(1.0 / truth[:, 0])
    eta = np.abs(truth[:, 1])
    predicted = np.full(len(pt), np.nan)
    for index in range(len(pt)):
        try:
            predicted[index] = algebraic_seed(common.track_hits(data, index, CUTOFF_CM))[3] * 1e4
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    if not np.isfinite(predicted).all():
        raise ValueError(f"Kasa failed on {np.count_nonzero(~np.isfinite(predicted))} tracks")
    with np.load(CODEX / "data/train_val_split.npz") as split:
        validation_idx = split["val_idx"]
    with np.load(CODEX / "results/outer_only_circle_method_predictions.npz") as saved:
        archived = saved["kasa_circle"] * 1e4
    if not np.allclose(predicted[validation_idx], archived, rtol=0, atol=1e-5):
        raise ValueError("Recomputed Kasa values disagree with saved validation predictions")

    residual = predicted - truth[:, 3] * 1e4
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    total = 0
    rows = []
    for group, (plo, phi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        xs, ys, lows, highs = [], [], [], []
        count = 0
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            selected = (pt >= plo) & (pt < phi) & (eta >= elo) & (eta < ehi)
            errors = residual[selected]
            n = len(errors)
            if n < MIN_TRACKS:
                raise ValueError(f"Only {n} Kasa tracks in pT [{plo}, {phi}) eta [{elo}, {ehi})")
            width = np.std(errors, ddof=1)
            indices = rng.integers(0, n, (BOOTSTRAPS, n))
            interval = np.quantile(np.std(errors[indices], axis=1, ddof=1), (0.16, 0.84))
            xs.append((elo + ehi) / 2)
            ys.append(width)
            lows.append(interval[0])
            highs.append(interval[1])
            count += n
            rows.append({"pt_low_gev": plo, "pt_high_gev": "inf" if np.isinf(phi) else phi,
                         "abs_eta_low": f"{elo:.1f}", "abs_eta_high": f"{ehi:.1f}",
                         "n_tracks": n, "sigma_um": width,
                         "bootstrap_16_um": interval[0], "bootstrap_84_um": interval[1]})
        total += count
        y = np.asarray(ys)
        ax.errorbar(xs, y, yerr=np.vstack((y - lows, np.asarray(highs) - y)),
                    fmt=MARKERS[group] + "-", color=COLORS[group], linewidth=1.8,
                    markersize=5, capsize=2.3, label=f"{label(plo, phi)} · N={count}")
    if total != len(pt):
        raise ValueError(f"Binning covered {total} of {len(pt)} Kasa tracks")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.7, 1000)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(r"Measured Kasa residual SD $\hat\sigma_{d_0}$ [$\mu$m]")
    ax.set_title(r"Kasa measured $d_0$ resolution — all tracks by true $p_T$")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvline(0.9, color="0.55", linestyle="--", linewidth=0.8)
    ax.axvspan(0.9, 1.0, color="0.95", zorder=0)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=8)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=240)
    plt.close(fig)
    with CSV_OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(OUTPUT)
    print(CSV_OUTPUT)
    print(f"{total} Kasa tracks in 45 pT–eta bins")


if __name__ == "__main__":
    main()
