"""Kasa d0 fits, linearized per-track uncertainties, and pull plots."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "outerml-kasa-uncertainty-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import common  # noqa: E402
from helix_fit import FitError, algebraic_seed  # noqa: E402

PT_EDGES = (0, 50, 100, 150, 200)
PULL_EDGES = np.linspace(-5, 5, 61)
BLUE = "#327e9a"
ORANGE = "#df8b31"


def kasa_d0_sigma(hits: np.ndarray, sigma_hit_cm: float) -> float:
    """Linearize the algebraic Kasa d0 in independent isotropic xy hit errors.

    The effective hit scale is the larger of the supplied floor and the
    circle's radial residual standard error when there are >3 hits.
    """
    x, y = hits[:, 0], hits[:, 1]
    design = np.column_stack((x, y, np.ones(len(hits))))
    beta, _, rank, _ = np.linalg.lstsq(design, -(x * x + y * y), rcond=None)
    if rank != 3:
        raise FitError("collinear hits")
    a, b, c = beta
    center_norm = np.hypot(a, b) / 2
    radius_sq = center_norm**2 - c
    if center_norm <= 0 or radius_sq <= 0:
        raise FitError("invalid circle")
    radius = np.sqrt(radius_sq)
    cross = np.diff(hits[:, :2], axis=0)
    radial = hits[:-1, :2] - np.array([-a / 2, -b / 2])
    orientation = np.mean(cross[:, 0] * radial[:, 1] - cross[:, 1] * radial[:, 0])
    sign = 1.0 if np.isclose(orientation, 0) else float(np.sign(orientation))

    # d0 = sign * (R - |center|); differentiate through the Kasa normal equations.
    gradient = sign * np.array([
        a * (1 / radius - 1 / center_norm) / 4,
        b * (1 / radius - 1 / center_norm) / 4,
        -1 / (2 * radius),
    ])
    residual = design @ beta + x * x + y * y
    influence = np.linalg.solve(design.T @ design, gradient)
    common_term = design @ influence
    ddx = -(common_term * (2 * x + a) + influence[0] * residual)
    ddy = -(common_term * (2 * y + b) + influence[1] * residual)
    radial_residual = np.hypot(x + a / 2, y + b / 2) - radius
    residual_scale = (
        np.sqrt(np.sum(radial_residual**2) / (len(hits) - 3))
        if len(hits) > 3 else 0.0
    )
    effective_sigma = max(sigma_hit_cm, residual_scale)
    sigma = effective_sigma * np.sqrt(np.sum(ddx * ddx + ddy * ddy))
    if not np.isfinite(sigma) or sigma <= 0:
        raise FitError("invalid uncertainty")
    return float(sigma)


def fit(data: dict, indices: np.ndarray, cutoffs: list[float], sigma_hit_cm: float) -> dict:
    n, m = len(indices), len(cutoffs)
    result = {
        "track_index": indices,
        "ids": data["ids"][indices],
        "truth": data["truth"][indices],
        "pt_gev": 1 / np.abs(data["truth"][indices, 0]),
        "cutoffs_cm": np.asarray(cutoffs),
        "fit": np.full((m, n, 5), np.nan),
        "sigma_d0_cm": np.full((m, n), np.nan),
        "n_hits": np.zeros((m, n), dtype=np.int16),
    }
    for j, cutoff in enumerate(cutoffs):
        for k, index in enumerate(indices):
            hits = common.track_hits(data, int(index), cutoff)
            result["n_hits"][j, k] = len(hits)
            if len(hits) < 3:
                continue
            try:
                state = algebraic_seed(hits)
                sigma = kasa_d0_sigma(hits, sigma_hit_cm)
            except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                continue
            if np.isfinite(state).all():
                result["fit"][j, k] = state
                result["sigma_d0_cm"][j, k] = sigma
        valid = np.isfinite(result["sigma_d0_cm"][j]).sum()
        print(f"r >= {cutoff:6.2f} cm: {valid:,}/{n:,} valid fits", flush=True)
    return result


def calibrate(result: dict) -> None:
    """Scale the shape of each radius's sigma on disjoint calibration events."""
    events = np.unique(result["ids"][:, 0])
    rng = np.random.default_rng(20260925)
    rng.shuffle(events)
    calibration = np.isin(result["ids"][:, 0], events[:round(0.4 * len(events))])
    result["calibration"] = calibration
    raw_sigma = result["sigma_d0_cm"]
    error = result["fit"][:, :, 3] - result["truth"][None, :, 3]
    scales = np.full(len(result["cutoffs_cm"]), np.nan)
    for j in range(len(scales)):
        valid = calibration & np.isfinite(error[j]) & np.isfinite(raw_sigma[j]) & (raw_sigma[j] > 0)
        if valid.sum() >= 20:
            scales[j] = np.sqrt(np.mean((error[j, valid] / raw_sigma[j, valid]) ** 2))
    result["calibration_scale"] = scales
    result["sigma_d0_calibrated_cm"] = raw_sigma * scales[:, None]
    result["pull_d0"] = error / result["sigma_d0_calibrated_cm"]


def summarize(pulls: np.ndarray, sigmas: np.ndarray, errors: np.ndarray, label: str) -> dict:
    valid = np.isfinite(pulls) & np.isfinite(sigmas) & (sigmas > 0)
    p, s, e = pulls[valid], sigmas[valid], errors[valid]
    return {
        "group": label, "n": len(p),
        "pull_mean": float(np.mean(p)) if len(p) else np.nan,
        "pull_rms": float(np.sqrt(np.mean(p**2))) if len(p) else np.nan,
        "coverage_1sigma": float(np.mean(np.abs(p) <= 1)) if len(p) else np.nan,
        "coverage_2sigma": float(np.mean(np.abs(p) <= 2)) if len(p) else np.nan,
        "median_predicted_sigma_um": float(np.median(s) * 1e4) if len(p) else np.nan,
        "rmse_um": float(np.sqrt(np.mean(e**2)) * 1e4) if len(p) else np.nan,
        "outside_plot_fraction": float(np.mean(np.abs(p) > 5)) if len(p) else np.nan,
    }


def pull_panel(ax, pulls: np.ndarray, title: str) -> None:
    valid = pulls[np.isfinite(pulls)]
    if len(valid):
        density = np.histogram(valid, bins=PULL_EDGES)[0] / (len(valid) * np.diff(PULL_EDGES))
        ax.stairs(density, PULL_EDGES, color=BLUE, linewidth=1.8,
                  label=f"Kasa (n={len(valid):,})")
    else:
        ax.text(0.5, 0.5, "Insufficient calibration tracks", ha="center",
                va="center", transform=ax.transAxes, fontsize=9)
    grid = np.linspace(-5, 5, 401)
    ax.plot(grid, np.exp(-grid * grid / 2) / np.sqrt(2 * np.pi), "k--", lw=1.5, label="N(0, 1)")
    ax.set(title=title, xlabel="(Kasa d₀ − true d₀) / predicted σd₀",
           ylabel="Probability density", xlim=(-5, 5))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)


def save_figure(fig, path: Path) -> None:
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_plots(result: dict, output: Path) -> list[dict]:
    pt = result["pt_gev"]
    evaluation = ~result["calibration"]
    cutoffs = result["cutoffs_cm"]
    pulls = result["pull_d0"]
    sigma = result["sigma_d0_calibrated_cm"]
    errors = result["fit"][:, :, 3] - result["truth"][None, :, 3]
    rows = []

    # Full detector and outer-only views, matching the existing energy plots.
    selected_cutoffs = [0, int(np.argmin(abs(cutoffs - 19.4994)))]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), constrained_layout=True)
    for i, j in enumerate(selected_cutoffs):
        for k, (low, high) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
            mask = evaluation & (pt >= low) & (pt <= high if high == PT_EDGES[-1] else pt < high)
            label = f"r ≥ {cutoffs[j]:.1f} cm; {low}–{high} GeV"
            pull_panel(axes[i, k], pulls[j, mask], label)
            row = summarize(pulls[j, mask], sigma[j, mask], errors[j, mask], label)
            row.update(view="energy", cutoff_cm=float(cutoffs[j]), pt_low_gev=low, pt_high_gev=high)
            rows.append(row)
    fig.suptitle("Kasa d₀ uncertainty pulls by true pT")
    save_figure(fig, output / "pull_by_energy.png")

    ncols = 2
    nrows = int(np.ceil(len(cutoffs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.8, 3.5 * nrows), constrained_layout=True)
    for j, cutoff in enumerate(cutoffs):
        label = f"r ≥ {cutoff:.1f} cm"
        pull_panel(axes.flat[j], pulls[j, evaluation], label)
        row = summarize(pulls[j, evaluation], sigma[j, evaluation], errors[j, evaluation], label)
        row.update(view="radius", cutoff_cm=float(cutoff), pt_low_gev="", pt_high_gev="")
        rows.append(row)
    for ax in axes.flat[len(cutoffs):]:
        ax.set_visible(False)
    fig.suptitle("Kasa d₀ uncertainty pulls by minimum hit radius")
    save_figure(fig, output / "pull_by_radius.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, metric, reference, title in (
        (axes[0], "pull_rms", 1.0, "Pull RMS"),
        (axes[1], "coverage_1sigma", 0.6827, "Fraction within ±1σ"),
    ):
        radius_rows = [row for row in rows if row["view"] == "radius"]
        ax.plot([row["cutoff_cm"] for row in radius_rows], [row[metric] for row in radius_rows],
                "o-", color=BLUE, linewidth=2)
        ax.axhline(reference, color="black", linestyle="--", linewidth=1, label="N(0, 1)")
        ax.set(xlabel="Minimum retained hit radius (cm)", ylabel=title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Kasa d₀ uncertainty calibration by radius")
    save_figure(fig, output / "calibration_by_radius.png")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Fit only the first N validation tracks")
    parser.add_argument("--sigma-hit-cm", type=float, default=0.0001,
                        help="Minimum effective independent xy hit error (default: 0.0001 cm)")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.sigma_hit_cm <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--sigma-hit-cm and --limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        indices = split["val_idx"]
    if args.limit:
        indices = indices[:args.limit]
    result = fit(data, indices, common.load_cutoffs(), args.sigma_hit_cm)
    calibrate(result)
    result["sigma_hit_floor_cm"] = np.array(args.sigma_hit_cm)
    np.savez_compressed(args.output / "predictions.npz", **result)
    rows = make_plots(result, args.output)
    with (args.output / "pull_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote predictions, metrics, and three plots to {args.output}")


if __name__ == "__main__":
    main()
