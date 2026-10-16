"""Paired circle-fit/old-MLP d0 resolution versus |eta| on held-out simhits.

Uses the archived cutoff=0 predictions from baseline_circle_fit.py and
mlp_sweep.py. Both archives were generated from the same clean hit table and
train/validation split. The optional tkLayout CSV must contain pt_low_gev,
pt_high_gev,eta,resolution_um; only exact pT interval matches are overlaid.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OVERNIGHT = os.path.join(os.path.dirname(BASE), "overnight")
sys.path.insert(0, os.path.join(OVERNIGHT, "scripts"))
import common

SOURCE_RESULTS = os.path.join(OVERNIGHT, "results")
RESULTS = os.path.join(BASE, "results")
PLOTS = os.path.join(BASE, "plots")
CM_TO_UM = 10_000.0
PT_EDGES = np.array([2, 10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200], dtype=float)
ETA_EDGES = np.arange(0.0, 0.901, 0.15)


def load_paired_tracks():
    circle = np.load(os.path.join(SOURCE_RESULTS, "baseline_circle_fit_predictions.npz"))
    mlp = np.load(os.path.join(SOURCE_RESULTS, "mlp_sweep_predictions.npz"))
    key = "cutoff_0.0000"
    if key not in circle or key not in mlp:
        raise ValueError("Both prediction archives must contain the all-hits cutoff")
    if not np.array_equal(circle["cutoffs"], mlp["cutoffs"]):
        raise ValueError("Prediction archives have different radius cutoffs")
    if not np.array_equal(circle["y_true"], mlp["y_true"]):
        raise ValueError("Prediction archives are not aligned on the same truth rows")

    # build_track_table and get_or_make_split are the exact ordering contract
    # used by both original prediction scripts.
    clean = common.load_clean_hits()
    tracks = common.build_track_table(clean)
    _, val_idx = common.get_or_make_split(len(tracks))
    truth = np.stack([tracks[i]["targets"] for i in val_idx])
    if truth.shape != circle["y_true"].shape or not np.allclose(
        truth, circle["y_true"], rtol=0, atol=1e-12
    ):
        raise ValueError("Current track IDs/split do not match archived predictions")

    metadata = clean[
        ["event", "sim_idx", "sim_pt", "sim_eta", "sim_q"]
    ].drop_duplicates(["event", "sim_idx"]).set_index(["event", "sim_idx"])
    ids = [(tracks[i]["event"], tracks[i]["sim_idx"]) for i in val_idx]
    meta = metadata.loc[ids].reset_index()
    if not np.allclose(meta["sim_q"].to_numpy() / np.abs(1 / truth[:, 0]), truth[:, 0], rtol=1e-5, atol=1e-9):
        raise ValueError("Truth pca_c charge/pT convention does not match sim_q")
    if not np.allclose(meta["sim_eta"], truth[:, 1], atol=1e-5):
        raise ValueError("sim_eta and pca_eta unexpectedly differ")

    out = meta[["event", "sim_idx", "sim_pt", "sim_eta"]].copy()
    out["true_pt_gev"] = np.abs(1.0 / truth[:, 0])
    out["true_eta"] = truth[:, 1]
    out["abs_true_eta"] = np.abs(truth[:, 1])
    out["true_d0_cm"] = truth[:, 3]
    out["circle_d0_cm"] = circle[key][:, 3]
    out["nn_d0_cm"] = mlp[key][:, 3]
    for method in ("circle", "nn"):
        out[f"{method}_error_um"] = (out[f"{method}_d0_cm"] - out["true_d0_cm"]) * CM_TO_UM
    if not np.isfinite(out[["true_pt_gev", "true_eta", "true_d0_cm"]]).all().all():
        raise ValueError("Nonfinite truth values")
    return out


def bootstrap_std(errors, rng, n_boot):
    # Percentile limits describe sampling uncertainty of this method's width.
    n = len(errors)
    sample_idx = rng.integers(0, n, size=(n_boot, n))
    samples = errors[sample_idx]
    stds = np.std(samples, axis=1, ddof=1)
    return np.quantile(stds, [0.16, 0.84])


def summarize(tracks, pt_edges, eta_edges, min_tracks, n_boot, seed):
    rng = np.random.default_rng(seed)
    rows = []
    pt = tracks["true_pt_gev"].to_numpy()
    eta = tracks["abs_true_eta"].to_numpy()
    for lo, hi in zip(pt_edges[:-1], pt_edges[1:]):
        for elo, ehi in zip(eta_edges[:-1], eta_edges[1:]):
            mask = (pt >= lo) & (pt < hi) & (eta >= elo) & (eta < ehi)
            group = tracks.loc[mask]
            for method in ("circle", "nn", "zero"):
                errors = (-group["true_d0_cm"] * CM_TO_UM).to_numpy() if method == "zero" else group[f"{method}_error_um"].to_numpy()
                errors = errors[np.isfinite(errors)]
                row = dict(pt_low_gev=lo, pt_high_gev=hi,
                           eta_low=elo, eta_high=ehi, eta_center=(elo + ehi) / 2,
                           method=method, n_tracks=len(errors),
                           n_bin_tracks=len(group), resolution_um=np.nan,
                           resolution_lo_um=np.nan, resolution_hi_um=np.nan,
                           bias_um=np.nan)
                if len(errors) >= min_tracks:
                    row["resolution_um"] = np.std(errors, ddof=1)
                    row["bias_um"] = np.mean(errors)
                    row["resolution_lo_um"], row["resolution_hi_um"] = bootstrap_std(errors, rng, n_boot)
                rows.append(row)
    return pd.DataFrame(rows)


def load_reference(path, pt_edges):
    if not path:
        return None
    ref = pd.read_csv(path)
    required = {"pt_low_gev", "pt_high_gev", "eta", "resolution_um"}
    if not required.issubset(ref.columns):
        raise ValueError(f"tkLayout CSV needs columns {sorted(required)}")
    if not np.isfinite(ref[list(required)].to_numpy(dtype=float)).all() or (ref["resolution_um"] <= 0).any():
        raise ValueError("tkLayout values must be finite and resolution must be positive")
    intervals = set(zip(pt_edges[:-1], pt_edges[1:]))
    actual = set(zip(ref.pt_low_gev, ref.pt_high_gev))
    if not actual.issubset(intervals):
        raise ValueError("tkLayout pT intervals must exactly match plotted intervals")
    return ref


def plot(summary, reference, pt_edges, output, *, title=None, nn_label="Old NN"):
    n_panels = len(pt_edges) - 1
    fig, axes = plt.subplots((n_panels + 2) // 3, 3, figsize=(15, 3.7 * ((n_panels + 2) // 3)),
                             sharex=True, sharey=True, layout="constrained")
    axes = np.ravel(axes)
    styles = {"circle": ("tab:blue", "Circle fit"), "nn": ("tab:orange", nn_label)}
    for i, (lo, hi) in enumerate(zip(pt_edges[:-1], pt_edges[1:])):
        ax = axes[i]
        subset = summary[(summary.pt_low_gev == lo) & (summary.pt_high_gev == hi)]
        for method, (color, label) in styles.items():
            data = subset[(subset.method == method) & subset.resolution_um.notna()]
            if data.empty:
                continue
            y = data.resolution_um.to_numpy()
            yerr = np.vstack([y - data.resolution_lo_um.to_numpy(),
                              data.resolution_hi_um.to_numpy() - y])
            ax.errorbar(data.eta_center, y, yerr=yerr, fmt="o-", color=color,
                        capsize=2.5, markersize=3, linewidth=1.4, label=label)
        zero = subset[(subset.method == "zero") & subset.resolution_um.notna()]
        if not zero.empty:
            ax.plot(zero.eta_center, zero.resolution_um, color="0.45", linestyle=":",
                    linewidth=1.3, label="Predict $d_0=0$")
        if reference is not None:
            data = reference[(reference.pt_low_gev == lo) & (reference.pt_high_gev == hi)].sort_values("eta")
            if not data.empty:
                ax.plot(data.eta, data.resolution_um, "k--", linewidth=1.7, label="tkLayout")
        ax.set_title(f"{lo:g} ≤ true $p_T$ < {hi:g} GeV")
        ax.set_yscale("log")
        ax.set_xlim(0, 0.9)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
        ax.set_xlabel(r"True $|\eta|$")
        ax.set_ylabel(r"$d_0$ residual SD [$\mu$m]")
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    fig.suptitle(title or r"Full detector simhits (pixel + outer): $d_0^{\rm pred}-d_0^{\rm true}$")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_bias(summary, pt_edges, output, *, title=None, nn_label="Old NN"):
    n_panels = len(pt_edges) - 1
    fig, axes = plt.subplots((n_panels + 2) // 3, 3, figsize=(15, 3.7 * ((n_panels + 2) // 3)),
                             sharex=True, sharey=True, layout="constrained")
    axes = np.ravel(axes)
    for i, (lo, hi) in enumerate(zip(pt_edges[:-1], pt_edges[1:])):
        ax = axes[i]
        subset = summary[(summary.pt_low_gev == lo) & (summary.pt_high_gev == hi)]
        ax.axhline(0, color="0.4", linewidth=1)
        for method, color, label in (("circle", "tab:blue", "Circle fit"),
                                     ("nn", "tab:orange", nn_label)):
            data = subset[(subset.method == method) & subset.bias_um.notna()]
            ax.plot(data.eta_center, data.bias_um, "o-", color=color,
                    markersize=3, linewidth=1.4, label=label)
        ax.set_title(f"{lo:g} ≤ true $p_T$ < {hi:g} GeV")
        ax.set_xlim(0, 0.9)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        ax.set_xlabel(r"True $|\eta|$")
        ax.set_ylabel(r"Mean $d_0$ error [$\mu$m]")
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    fig.suptitle(title or r"Full detector simhits (pixel + outer): signed $d_0$ bias")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tklayout-csv", help="Optional reference CSV with exact pT intervals")
    parser.add_argument("--pt-edges", nargs="+", type=float, default=PT_EDGES)
    parser.add_argument("--eta-edges", nargs="+", type=float, default=ETA_EDGES)
    parser.add_argument("--min-tracks", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    pt_edges, eta_edges = np.asarray(args.pt_edges), np.asarray(args.eta_edges)
    if any(np.diff(pt_edges) <= 0) or any(np.diff(eta_edges) <= 0):
        parser.error("Bin edges must be strictly increasing")
    if args.bootstrap < 10 or args.min_tracks < 2:
        parser.error("Need at least 10 bootstrap replicates and two tracks per bin")
    reference = load_reference(args.tklayout_csv, pt_edges)
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    tracks = load_paired_tracks()
    tracks.to_csv(os.path.join(RESULTS, "paired_d0_tracks.csv"), index=False)
    summary = summarize(tracks, pt_edges, eta_edges, args.min_tracks, args.bootstrap, args.seed)
    summary.to_csv(os.path.join(RESULTS, "d0_resolution_vs_eta.csv"), index=False)
    output = os.path.join(PLOTS, "d0_resolution_vs_eta.png")
    plot(summary, reference, pt_edges, output)
    bias_output = os.path.join(PLOTS, "d0_bias_vs_eta.png")
    plot_bias(summary, pt_edges, bias_output)
    print(f"Saved {len(tracks)} paired tracks, {len(summary)} bin/method rows, and plots in {PLOTS}")
    print(f"Valid bins: {summary.groupby('method').resolution_um.count().to_dict()}")
    print("tkLayout overlay: " + (args.tklayout_csv or "pending numeric reference data"))


if __name__ == "__main__":
    main()
