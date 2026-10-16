"""CERN-style resolution vs |eta|: FastFit vs one 8x8 net per track parameter (FPGA candidate).

Model: small-NN/z0d0_64x64 runs nll_direct_8x8_ff_only_split_c-eta-phi-d0-z0_seed*: five independent
8x8 ReLU nets, each fed only the 5 FastFit parameters. d0 net predicts true d0 directly; the other
four predict the truth - FastFit correction. Predictions use the ap_fixed emulation from analyze.py
(inputs <18,10>, weights <18,4>, activations <20,10>). z0 falls back to FastFit for the 1% of tracks
with the largest predicted z0 sigma (threshold from training tracks), as in the summary PDF.
Sample: 12,126 held-out tracks (rng 42, 80/20) of 60,634, truth outer-tracker hits, |eta| < 2.8.
Width per bin = sample SD of signed residuals (ddof=1), bars = 16-84% bootstrap, as in the earlier slides.

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python small-NN/eta-vs-param/plot_small_nn_vs_eta.py [seed]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "z0d0_64x64"
sys.path.insert(0, str(RUNS)), sys.path.insert(0, str(RUNS.parent))
from analyze import FIXED, GATE_PCT, forward  # noqa: E402
from pipeline import wrap_angle_np  # noqa: E402
from train import load  # noqa: E402

OUT = HERE / "plots" / "small_nn"
CERN = HERE / "plots" / "cern-baseline-transverse_impact_param_resolution.png"
SEEDS = (42, 1337, 2024)
# same pT groups, colors and markers as plot_nn_uncertainty_error_correlation.py
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
MARKERS = ("o", "s", "^", "D", "P")
ETA_EDGES = np.round(np.arange(0, 2.81, 0.1), 2)
MIN_TRACKS, BOOT = 20, 500
# CERN tkLayout conventions: delta pT/pT, delta phi, delta cot(theta), delta d0, delta z0
PARAMS = {
    "pt": dict(label=r"$\delta p_T/p_T$ [%]", title="Transverse momentum", ylim=(1e-3, 50)),
    "phi": dict(label=r"$\delta\phi$ [mrad]", title=r"Azimuth $\phi$", ylim=(1e-4, 10)),
    "cot": dict(label=r"$\delta\cot\theta$", title=r"Polar angle ($\cot\theta=\sinh\eta$)", ylim=(1e-6, 1e-1)),
    "d0": dict(label=r"$\delta d_0$ [$\mu$m]", title="Transverse impact parameter", ylim=(1, 5000)),
    "z0": dict(label=r"$\delta z_0$ [$\mu$m]", title="Longitudinal impact parameter", ylim=(1, 5000)),
}


def residuals(pred, truth):
    """Signed residuals in plot units; pred/truth columns are c, eta, phi, d0, z0 (cm, rad)."""
    pt_p, pt_t = 1 / np.abs(pred[:, 0]), 1 / np.abs(truth[:, 0])
    return dict(pt=100 * (pt_p - pt_t) / pt_t, phi=1e3 * wrap_angle_np(pred[:, 2] - truth[:, 2]),
                cot=np.sinh(pred[:, 1]) - np.sinh(truth[:, 1]), d0=1e4 * (pred[:, 3] - truth[:, 3]),
                z0=1e4 * (pred[:, 4] - truth[:, 4]))


def predictions(seed):
    """FastFit, NN (fixed point) and truth on the validation tracks, canonical phi frame."""
    arrays, tr, va, b = load("direct", "ff_only", cols=[0, 1, 2, 3, 4])
    sd = torch.load(RUNS / "results" / f"nll_direct_8x8_ff_only_split_c-eta-phi-d0-z0_seed{seed}.pt")
    x_tr, x_va = b.x_train.double().numpy(), b.x_val.double().numpy()
    mu, lv = forward(sd, x_va, FIXED)
    _, lv_tr = forward(sd, x_tr, FIXED)
    nn = b.fast_val.numpy() + mu * b.y_std + b.y_mean  # fast_fit d0 is zeroed for the direct d0 target
    fastfit = np.array(arrays["fast_fit"][va])
    fastfit[:, 3] = arrays["fast_fit_raw"][va][:, 3]
    gate = lv[:, 4] > np.percentile(lv_tr[:, 4], GATE_PCT)
    nn[gate, 4] = fastfit[gate, 4]
    truth = arrays["y_truth"][va]
    # FastFit z0 sits a constant ~+196 um off truth; the one-adder alternative to a z0 net (offset from TRAINING tracks)
    offset = np.median(arrays["fast_fit_raw"][tr, 4] - arrays["y_truth_raw"][tr, 4])
    shifted = fastfit.copy()
    shifted[:, 4] -= offset
    sigma = np.exp(0.5 * lv) * b.y_std  # predicted per-track sigma, native units (cm for d0/z0)
    return dict(truth=truth, truth_raw=arrays["y_truth_raw"][va], pt=arrays["pt_gev"][va], eta=arrays["abs_eta"][va], z0_offset_um=1e4 * offset,
                sigma_d0=1e4 * sigma[:, 3], sigma_z0=1e4 * sigma[:, 4], z0_gated=gate,
                fastfit=residuals(fastfit, truth), nn=residuals(nn, truth), shifted=residuals(shifted, truth),
                zero_d0=-1e4 * truth[:, 3])


def sd(r, axis=None):
    return np.std(r, axis=axis, ddof=1)


def s68(r, axis=None):
    """Robust core width: half the 16-84% spread (= sigma for a Gaussian), blind to the few outlier tracks."""
    lo, hi = np.percentile(r, (15.87, 84.13), axis=axis)
    return (hi - lo) / 2


def width(r, rng, stat=sd):
    boot = stat(r[rng.integers(0, len(r), (BOOT, len(r)))], axis=1)
    return stat(r), *np.quantile(boot, (0.16, 0.84))


def binned(r, eta, sel, edges=ETA_EDGES, min_tracks=MIN_TRACKS, stat=sd):
    rng = np.random.default_rng(42)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = sel & (eta >= lo) & (eta < hi)
        if m.sum() >= min_tracks:
            rows.append(((lo + hi) / 2, int(m.sum()), *width(r[m], rng, stat)))
    return np.array(rows).reshape(-1, 5)  # eta, n, sd, lo, hi


def style(ax, ylim, xmax=3.0):
    ax.set_yscale("log")
    ax.set_xlim(0, xmax)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"True $|\eta|$")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvspan(2.8, xmax, color="0.95", zorder=0)


def errorbar(ax, b, **kw):
    ax.errorbar(b[:, 0], b[:, 2], yerr=[b[:, 2] - b[:, 3], b[:, 4] - b[:, 2]], capsize=2, markersize=4, linewidth=1.5, **kw)


def plot_by_pt(P, key):
    """Slide-6/7 style: one panel per method, one curve per true-pT group."""
    cfg = PARAMS[key]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, layout="constrained")
    for ax, method, name in ((axes[0], "fastfit", "FastFit (helix fit)"), (axes[1], "nn", "FastFit + 8×8 NN (fixed point)")):
        for g, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
            sel = (P["pt"] >= lo) & (P["pt"] < hi)
            lab = rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T={lo:g}$–{hi:g} GeV"
            errorbar(ax, binned(P[method][key], P["eta"], sel), fmt=MARKERS[g] + "-", color=COLORS[g], label=f"{lab} · N={sel.sum()}")
        if key == "d0":
            z = binned(P["zero_d0"], P["eta"], np.ones(len(P["eta"]), bool))
            ax.plot(z[:, 0], z[:, 2], ":", color="0.4", lw=1.5, label=r"predict $d_0=0$ (all $p_T$)")
        style(ax, cfg["ylim"])
        ax.set_title(f"{cfg['title']}: {name}", fontsize=11)
    axes[0].set_ylabel(cfg["label"])
    axes[1].legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="0.88")
    fig.savefig(OUT / f"{key}_vs_eta_by_pt.png", dpi=200)
    plt.close(fig)


def plot_d0_vs_cern(P):
    """CERN figure next to FastFit and NN at nearly fixed pT, CERN axes (0-4, 1-5000 um), CERN colors."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained")
    axes[0].imshow(mpimg.imread(CERN))
    axes[0].axis("off")
    axes[0].set_title("CERN tkLayout reference (1, 10, 100 GeV)", fontsize=11)
    for ax, method, name in ((axes[1], "fastfit", "FastFit"), (axes[2], "nn", "FastFit + 8×8 NN (fixed point)")):
        for c, col in ((10, "#1947e5"), (100, "#db2525")):
            sel = np.abs(P["pt"] - c) <= 0.1 * c
            b = binned(P[method]["d0"], P["eta"], sel, min_tracks=10)
            errorbar(ax, b, fmt="s-", color=col, label=rf"$p_T\approx{c}$ GeV (±10%, N={sel.sum()})")
        z = binned(P["zero_d0"], P["eta"], np.ones(len(P["eta"]), bool))
        ax.plot(z[:, 0], z[:, 2], ":", color="0.4", lw=1.5, label=r"predict $d_0=0$")
        style(ax, (1, 5000), xmax=4)
        ax.set_ylabel(r"$\delta d_0$ [$\mu$m]")
        ax.set_title(f"{name}, this sample (no tracks at 1 GeV)", fontsize=11)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(OUT / "d0_fixed_pt_vs_cern.png", dpi=200)
    plt.close(fig)


def plot_overview(P):
    """All five parameters, all pT: FastFit dashed, NN solid. Top: SD (slide definition); bottom: core width."""
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), layout="constrained")
    every = np.ones(len(P["eta"]), bool)
    for row, stat, what in ((0, sd, "SD"), (1, s68, r"core $\sigma_{68}$")):
        for ax, (key, cfg) in zip(axes[row], PARAMS.items()):
            errorbar(ax, binned(P["fastfit"][key], P["eta"], every, stat=stat), fmt="o--", color="0.45", label="FastFit")
            errorbar(ax, binned(P["nn"][key], P["eta"], every, stat=stat), fmt="s-", color="C4", label="+ 8×8 NN")
            if key == "d0":
                z = binned(P["zero_d0"], P["eta"], every, stat=stat)
                ax.plot(z[:, 0], z[:, 2], ":", color="k", lw=1.2, label="predict 0")
            style(ax, cfg["ylim"])
            ax.set_title(f"{cfg['title']}: {what}", fontsize=10)
            ax.set_ylabel(cfg["label"])
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.savefig(OUT / "all_params_vs_eta.png", dpi=200)
    fig.savefig(OUT / "all_params_vs_eta.pdf")
    plt.close(fig)


Z0_METHODS = (("fastfit", "FastFit", "o--", "0.45"), ("shifted", "FastFit − const", "D-", "C2"), ("nn", "FastFit + 8×8 NN", "s-", "C4"))


def z0_table(P):
    """Slide-style per-|eta| table for z0: track counts (all, 10 and 100 GeV +-10%) and, per method,
    median |error| (sees bias), core sigma68 and SD (both blind to a constant bias). All in um."""
    e, pt = P["eta"], P["pt"]
    edges = np.round(np.arange(0, 2.81, 0.2), 2)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (e >= lo) & (e < hi)
        if m.sum() < 10:  # top bins hold only a handful of tracks
            continue
        row = {"abs_eta_low": lo, "abs_eta_high": hi, "n_tracks": int(m.sum()),
               "n_10gev": int((m & (np.abs(pt - 10) <= 1)).sum()), "n_100gev": int((m & (np.abs(pt - 100) <= 10)).sum())}
        for key, *_ in Z0_METHODS:
            r = P[key]["z0"][m]
            row |= {f"{key}_median_abs": np.median(np.abs(r)), f"{key}_s68": s68(r), f"{key}_sd": sd(r)}
        rows.append(row)
    with (OUT / "z0_by_eta.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    head = ("| True abs(eta) | Tracks | 10 GeV | 100 GeV | median abs err: FastFit | FastFit − const | NN "
            "| core σ68: FastFit | FastFit − const | NN |\n|" + "---|" * 10 + "\n")
    body = "".join(f"| {r['abs_eta_low']:.1f}–{r['abs_eta_high']:.1f} | {r['n_tracks']} | {r['n_10gev']} | {r['n_100gev']} | "
                   + " | ".join(f"{r[f'{k}_median_abs']:.0f}" for k, *_ in Z0_METHODS) + " | "
                   + " | ".join(f"{r[f'{k}_s68']:.0f}" for k, *_ in Z0_METHODS) + " |\n" for r in rows)
    (OUT / "z0_by_eta.md").write_text(f"z0 per |eta| bin, um, {len(e)} test tracks; const = {P['z0_offset_um']:.1f} um "
                                      f"(training-track median FastFit offset). 10/100 GeV = true pT within ±10%.\n\n" + head + body)
    print(head + body)


def plot_z0(P):
    """z0 median |error| (shows the offset) next to core width (blind to it), all pT."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    every = np.ones(len(P["eta"]), bool)
    med = lambda r, axis=None: np.median(np.abs(r), axis=axis)
    for ax, stat, ylab in ((axes[0], med, r"median $|\delta z_0|$ [$\mu$m]"), (axes[1], s68, r"core $\sigma_{68}(\delta z_0)$ [$\mu$m]")):
        for key, lab, fmt, col in Z0_METHODS:
            errorbar(ax, binned(P[key]["z0"], P["eta"], every, stat=stat), fmt=fmt, color=col, label=lab)
        style(ax, (5, 2000))
        ax.set_ylabel(ylab)
    axes[0].set_title(f"Median error: sees the +{P['z0_offset_um']:.0f} µm FastFit offset", fontsize=11)
    axes[1].set_title("Core width: blind to the offset; no method narrows it", fontsize=11)
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.savefig(OUT / "z0_offset_vs_eta.png", dpi=200)
    fig.savefig(OUT / "z0_offset_vs_eta.pdf")
    plt.close(fig)


def summary_table():
    """Inclusive SD and median |residual| per parameter, NN mean and range over 3 seeds."""
    rows = {}
    for seed in SEEDS:
        P = predictions(seed)
        for key in PARAMS:
            for method in ("fastfit", "nn"):
                r = P[method][key]
                rows.setdefault((key, method), []).append((sd(r), s68(r)))
    with (OUT / "inclusive_resolution.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["param", "method", "sd_mean", "sd_min", "sd_max", "s68_mean", "s68_min", "s68_max"])
        for (key, method), v in rows.items():
            v = np.array(v)
            w.writerow([key, method, *[f"{x:.4g}" for x in (v[:, 0].mean(), v[:, 0].min(), v[:, 0].max(),
                                                            v[:, 1].mean(), v[:, 1].min(), v[:, 1].max())]])
            print(f"{key:4} {method:8} SD {v[:, 0].mean():9.4g} [{v[:, 0].min():.4g}, {v[:, 0].max():.4g}]  "
                  f"s68 {v[:, 1].mean():9.4g} [{v[:, 1].min():.4g}, {v[:, 1].max():.4g}]")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    P = predictions(seed)
    assert len(P["eta"]) == 12126 and (P["eta"] < 2.8).all()
    for key in PARAMS:
        plot_by_pt(P, key)
    plot_d0_vs_cern(P)
    plot_overview(P)
    plot_z0(P)
    z0_table(P)
    summary_table()
    print(f"plots for seed {seed} in {OUT}")


if __name__ == "__main__":
    main()
