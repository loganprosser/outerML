"""Plots for the small-NN deck, in the style of small-NN/eta-vs-param/plot_nn_uncertainty_by_eta_all_pt.py.

Per-track plots: seed-42 run nll_direct_8x8_ff_only_split_c-eta-phi-d0-z0 (one 8x8 net per parameter, 5 FastFit
inputs, fixed point), on the 12,126 held-out tracks of small-NN/data/filtered_particles_noEta.csv.
Model-comparison plots: small-NN/z0d0_64x64/results/{summary,bdt_sweep*}.json (mean of 3 seeds, fixed point).

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/deck/make_deck_plots.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTER = HERE.parents[1]
sys.path.insert(0, str(OUTER / "small-NN" / "eta-vs-param"))
from plot_small_nn_vs_eta import predictions, s68  # noqa: E402

PLOTS = HERE / "plots"
RES = OUTER / "small-NN" / "z0d0_64x64" / "results"
# same pT groups, colors and markers as small-NN/eta-vs-param/plot_nn_uncertainty_error_correlation.py
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
MARKERS = ("o", "s", "^", "D", "P")
ETA_EDGES = np.round(np.arange(0, 2.81, 0.2), 2)
MIN_TRACKS, BOOT = 20, 1000
VU13P_DSP, VU13P_LUT, BUDGET_DSP = 12_288, 1_728_000, 2000
ZERO_D0 = 8.93


def label(lo, hi):
    return rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T={lo:g}$–{hi:g} GeV"


def grid(ax):
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")


def eta_axes(ax, ylim, ylabel, title):
    ax.set_yscale("log")
    ax.set_xlim(0, 3)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(0, 3.01, 0.2))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    grid(ax)
    ax.axvline(2.8, color="0.55", linestyle="--", linewidth=0.8)
    ax.axvspan(2.8, 3.0, color="0.95", zorder=0)


def binned(P, values, kind):
    """kind 'measured': sample SD of signed residuals (ddof=1); 'predicted': sqrt(mean sigma^2). 16-84% bootstrap."""
    rng = np.random.default_rng(42)
    out = []
    for g, (plo, phi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        in_pt = (P["pt"] >= plo) & (P["pt"] < phi)
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            m = in_pt & (P["eta"] >= elo) & (P["eta"] < ehi)
            n = int(m.sum())
            if n < MIN_TRACKS:
                continue
            v = values[m]
            f = (lambda a, axis=None: np.sqrt(np.mean(a ** 2, axis=axis))) if kind == "predicted" else \
                (lambda a, axis=None: np.std(a, axis=axis, ddof=1))
            boot = f(v[rng.integers(0, n, (BOOT, n))], axis=1)
            out.append(dict(group=g, eta=(elo + ehi) / 2, n=n, value=float(f(v)), ci=np.quantile(boot, (0.16, 0.84))))
    return out


def plot_by_pt(rows, ylim, ylabel, title, path, extra=None):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for g, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        sub = [r for r in rows if r["group"] == g]
        x, y = np.array([r["eta"] for r in sub]), np.array([r["value"] for r in sub])
        ci = np.array([r["ci"] for r in sub])
        ax.errorbar(x, y, yerr=np.vstack((y - ci[:, 0], ci[:, 1] - y)), fmt=MARKERS[g] + "-", color=COLORS[g],
                    linewidth=1.8, markersize=5, capsize=2.3, label=f"{label(lo, hi)} · N={sum(r['n'] for r in sub)}")
    if extra:
        extra(ax)
    eta_axes(ax, ylim, ylabel, title)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.88", fontsize=8)
    fig.savefig(PLOTS / path, dpi=240)
    plt.close(fig)


def plot_parity(pred_rows, meas_rows, lim, unit, title, path):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.plot(lim, lim, "k--", linewidth=1.2, label="Predicted = measured")
    key = lambda r: (r["group"], r["eta"])
    meas = {key(r): r for r in meas_rows}
    for g, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        pairs = [(r, meas[key(r)]) for r in pred_rows if r["group"] == g and key(r) in meas]
        x = np.array([p["value"] for p, _ in pairs])
        y = np.array([m["value"] for _, m in pairs])
        ci = np.array([m["ci"] for _, m in pairs])
        ax.errorbar(x, y, yerr=np.vstack((y - ci[:, 0], ci[:, 1] - y)), fmt=MARKERS[g], linestyle="none",
                    color=COLORS[g], markersize=5, capsize=1.8, alpha=0.88, label=label(lo, hi))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(rf"NN predicted $\sqrt{{\langle\sigma^2\rangle}}$ [{unit}]")
    ax.set_ylabel(f"Measured NN residual SD [{unit}]")
    ax.set_title(title)
    grid(ax)
    ax.grid(True, which="minor", linestyle=":", color="0.84")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.text(0.98, 0.05, "Each point is one pT–eta bin (≥20 tracks)", ha="right", va="bottom",
            transform=ax.transAxes, fontsize=8.5, color="0.35")
    fig.savefig(PLOTS / path, dpi=240)
    plt.close(fig)


def per_track(P):
    d0_nn, d0_ff, z0_nn, z0_ff, z0_c = (P["nn"]["d0"], P["fastfit"]["d0"], P["nn"]["z0"], P["fastfit"]["z0"],
                                        P["shifted"]["z0"])
    zero = lambda ax: ax.plot(*np.array([(r["eta"], r["value"]) for r in binned(dict(P, pt=np.full_like(P["pt"], 50.0)),
                                                                                 P["zero_d0"], "measured")]).T,
                              ":", color="0.3", lw=1.6, label=r"predict $d_0=0$ (all $p_T$)")
    um = r"[$\mu$m]"
    d0_ff_rows, d0_nn_rows = binned(P, d0_ff, "measured"), binned(P, d0_nn, "measured")
    d0_pred_rows = binned(P, P["sigma_d0"], "predicted")
    plot_by_pt(d0_ff_rows, (0.7, 1000), rf"Measured FastFit residual SD $\hat\sigma_{{d_0}}$ {um}",
               r"FastFit measured $d_0$ resolution — all tracks by true $p_T$", "d0_fastfit_measured.png", zero)
    plot_by_pt(d0_nn_rows, (0.7, 1000), rf"Measured NN residual SD $\hat\sigma_{{d_0}}$ {um}",
               r"8×8 NN measured $d_0$ resolution — all tracks by true $p_T$", "d0_nn_measured.png", zero)
    plot_by_pt(d0_pred_rows, (0.7, 1000), rf"NN predicted $\sqrt{{\langle\sigma_{{d_0}}^2\rangle}}$ {um}",
               r"8×8 NN predicted $d_0$ sigma — all tracks by true $p_T$", "d0_nn_predicted.png")
    plot_parity(d0_pred_rows, d0_nn_rows, (3, 30), r"$\mu$m", r"8×8 NN predicted vs measured $d_0$ sigma", "d0_parity.png")

    z0_ff_rows, z0_nn_rows = binned(P, z0_ff, "measured"), binned(P, z0_nn, "measured")
    z0_pred_rows = binned(P, P["sigma_z0"], "predicted")
    plot_by_pt(z0_ff_rows, (5, 20000), rf"Measured FastFit residual SD $\hat\sigma_{{z_0}}$ {um}",
               r"FastFit measured $z_0$ resolution — all tracks by true $p_T$", "z0_fastfit_measured.png")
    plot_by_pt(z0_nn_rows, (5, 20000), rf"Measured NN residual SD $\hat\sigma_{{z_0}}$ {um}",
               r"8×8 NN measured $z_0$ resolution — all tracks by true $p_T$", "z0_nn_measured.png")
    plot_by_pt(z0_pred_rows, (5, 20000), rf"NN predicted $\sqrt{{\langle\sigma_{{z_0}}^2\rangle}}$ {um}",
               r"8×8 NN predicted $z_0$ sigma — all tracks by true $p_T$", "z0_nn_predicted.png")
    plot_parity(z0_pred_rows, z0_nn_rows, (8, 20000), r"$\mu$m", r"8×8 NN predicted vs measured $z_0$ sigma", "z0_parity.png")

    phi_ff, phi_nn = binned(P, P["fastfit"]["phi"], "measured"), binned(P, P["nn"]["phi"], "measured")
    plot_by_pt(phi_ff, (0.01, 20), r"Measured FastFit residual SD $\hat\sigma_\phi$ [mrad]",
               r"FastFit measured $\phi$ resolution — all tracks by true $p_T$", "phi_fastfit_measured.png")
    plot_by_pt(phi_nn, (0.01, 20), r"Measured NN residual SD $\hat\sigma_\phi$ [mrad]",
               r"8×8 NN measured $\phi$ resolution — all tracks by true $p_T$", "phi_nn_measured.png")

    # z0: median |error| sees the constant FastFit offset, core width does not
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for r, lab, fmt, col in ((z0_ff, "FastFit", "o--", "0.45"), (z0_c, f"FastFit − {P['z0_offset_um']:.0f} µm", "D-", "#009E73"),
                             (z0_nn, "FastFit + 8×8 NN", "s-", "#CC79A7")):
        x, y = [], []
        for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            m = (P["eta"] >= lo) & (P["eta"] < hi)
            if m.sum() >= MIN_TRACKS:
                x.append((lo + hi) / 2)
                y.append(np.median(np.abs(r[m])))
        ax.plot(x, y, fmt, color=col, linewidth=1.8, markersize=5, label=lab)
    eta_axes(ax, (5, 2000), r"median $|z_0^{pred}-z_0^{true}|$ [$\mu$m]", r"$z_0$ median error — all tracks")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.88", fontsize=9)
    fig.savefig(PLOTS / "z0_offset.png", dpi=240)
    plt.close(fig)

    # bin-size tables: tracks per (eta bin, pT group); same bins for every per-track plot
    with (PLOTS / "bin_counts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eta_lo", "eta_hi", *[label(lo, hi) for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:])], "all"])
        for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            m = (P["eta"] >= lo) & (P["eta"] < hi)
            w.writerow([lo, hi, *[int((m & (P["pt"] >= a) & (P["pt"] < b)).sum()) for a, b in zip(PT_EDGES[:-1], PT_EDGES[1:])],
                        int(m.sum())])
    cov = lambda r, s: (np.mean(np.abs(r) < s), np.mean(np.abs(r) < 2 * s))
    stats = dict(d0_cov=cov(d0_nn, P["sigma_d0"]), z0_cov=cov(z0_nn[~P["z0_gated"]], P["sigma_z0"][~P["z0_gated"]]),
                 d0_pred_rms=float(np.sqrt(np.mean(P["sigma_d0"] ** 2))), d0_meas_rmse=float(np.sqrt(np.mean(d0_nn ** 2))),
                 z0_offset_um=float(P["z0_offset_um"]))
    (PLOTS / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


# ---------------------------------------------------------------- model comparison (3-seed means, fixed point)
S = json.loads((RES / "summary.json").read_text())
BDT_FF = json.loads((RES / "bdt_sweep_ff.json").read_text()) + json.loads((RES / "bdt_sweep_ff_big.json").read_text())


def run(arch, inputs="all", split=False, frame="canonical"):
    return next((r for r in S["runs"] if (r["arch"], r["inputs"], r["frame"], r["band"], r["split"]) ==
                 (arch, inputs, frame, "overall", split)), None)


def stat(r, key="d0_rmse"):
    v = np.array([s["fixed"][key] for s in r["seeds"]])
    return v.mean(), v.min(), v.max()


def model_plots():
    pct = lambda r: 100 * r["dsp"] / VU13P_DSP
    fams = [("NN, 35 inputs (6 hits + FastFit), 1 shared net", "all", ["8x8", "16x16", "32x32", "48x48", "64x64"], False, "#0072B2", "o"),
            ("NN, 5 FastFit inputs, 1 shared net", "ff_only", ["8x8", "16x16", "32x32", "64x64", "128x128", "256x128"], False, "#D55E00", "s"),
            ("NN, 5 FastFit inputs, separate $d_0$ / $z_0$ nets", "ff_only", ["4x4", "8x8", "16x16", "32x32", "64x64", "128x128", "256x128"], True, "#CC79A7", "D")]

    def base(ax, xmax):
        ax.set_xscale("log")
        ax.axhline(ZERO_D0, color="0.3", ls=":", lw=1.6)
        ax.text(0.011, ZERO_D0 + 0.015, r"predict $d_0=0$", fontsize=9, color="0.3")
        ax.axvline(100 * BUDGET_DSP / VU13P_DSP, color="0.55", ls="--", lw=0.9)
        ax.text(100 * BUDGET_DSP / VU13P_DSP * 1.06, 9.02, "NN budget\n≈2k DSP", fontsize=8, color="0.4", va="top")
        ax.set_xlim(0.01, xmax)
        ax.set_ylim(8.2, 9.05)
        ax.set_xlabel("% of one VU13P  (NN: DSPs, BDT: LUTs)")
        ax.set_ylabel(r"$d_0$ RMSE [$\mu$m]  (12,126 test tracks)")
        grid(ax)

    def nn_line(ax, label, inputs, archs, split, c, m, annotate=True):
        rows = sorted((r for a in archs if (r := run(a, inputs, split))), key=pct)
        mean, lo, hi = np.array([stat(r) for r in rows]).T
        ax.errorbar([pct(r) for r in rows], mean, yerr=[mean - lo, hi - mean], fmt=m + "-", color=c, linewidth=1.8,
                    markersize=5, capsize=2.3, label=label)
        for r, y in zip(rows, mean) if annotate else ():
            ax.annotate(r["arch"].replace("x", "×"), (pct(r), y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=c)

    # 1. why remove the hits: 35 inputs vs 5 inputs at the same size, shared nets
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for f in fams[:2]:
        nn_line(ax, *f)
    base(ax, 30)
    ax.set_title(r"Removing the hits: same $d_0$, fewer DSPs (shared nets, mean of 3 seeds)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=8)
    fig.savefig(PLOTS / "hits_vs_nohits.png", dpi=240)
    plt.close(fig)

    # 2. why separate nets: shared vs split, both 5 FastFit inputs
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for f in fams[1:]:
        nn_line(ax, *f)
    base(ax, 200)
    ax.set_title(r"Shared net collapses to 'predict 0' when small; separate nets don't")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=8)
    fig.savefig(PLOTS / "shared_vs_split.png", dpi=240)
    plt.close(fig)

    # 3. why smaller: everything from 0.4% of the chip upward is on the same floor, incl. BDTs and > whole chip
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    nn_line(ax, *fams[2])
    nn_line(ax, "NN, 5 FastFit inputs, 3 layers 64×64×64 (separate)", "ff_only", ["64x64x64"], True, "#0072B2", "^", annotate=False)
    for d, c in zip((3, 4, 6, 8), ("#fdbb84", "#fc8d59", "#e34a33", "#b30000")):
        rows = sorted((b for b in BDT_FF if b["depth"] == d), key=lambda b: b["trees"])
        ax.plot([100 * b["luts"] / VU13P_LUT for b in rows], [b["d0_rmse_q"] for b in rows], "v-", color=c, markersize=4,
                linewidth=1.2, label=f"BDT depth {d}, 25–1600 trees (1 seed)")
    ax.axvline(100, color="k", lw=0.9)
    ax.text(105, 8.24, "whole\nchip", fontsize=8)
    base(ax, 500)
    ax.set_title(r"Bigger does not help: $d_0$ floor ≈ 8.3 µm from 0.4% of the chip up")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.88", fontsize=7.5, ncol=2)
    fig.savefig(PLOTS / "bigger_no_help.png", dpi=240)
    plt.close(fig)

    # 4. which inputs (64x64): hits add nothing on top of FastFit; hits alone = predict 0
    items = [("all 35 (6 hits + FastFit)", run("64x64")), ("hits 1–3 + FastFit", run("64x64", "inner3_ff")),
             ("hits 4–6 + FastFit", run("64x64", "outer3_ff")), ("FastFit only (5)", run("64x64", "ff_only")),
             (r"FastFit $c,d_0,z_0$ (no $\eta,\phi$)", run("32x32", "ff_c_d0_z0")), (r"FastFit $d_0,z_0$ only", run("32x32", "ff_d0_z0")),
             ("hits only (30)", run("64x64", "hits_only"))]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    y = -np.arange(len(items))
    mean, lo, hi = np.array([stat(r) for _, r in items]).T
    ax.errorbar(mean, y, xerr=[mean - lo, hi - mean], fmt="o", color="#0072B2", markersize=7, capsize=3)
    ax.axvline(ZERO_D0, color="0.3", ls=":", lw=1.6)
    ax.text(ZERO_D0 + 0.01, 0.3, r"predict $d_0=0$", fontsize=9, color="0.3")
    ax.set_yticks(y, [f"{n}  ({r['arch'].replace('x', '×')})" for n, r in items])
    ax.set_xlim(8.2, 9.1)
    ax.set_xlabel(r"$d_0$ RMSE [$\mu$m]  (12,126 test tracks, mean of 3 seeds)")
    ax.set_title("What the NN needs as input")
    grid(ax)
    fig.savefig(PLOTS / "inputs.png", dpi=240)
    plt.close(fig)

    # 5. permutation importance, 64x64 on all 35 inputs
    groups = ["hit1", "hit2", "hit3", "hit4", "hit5", "hit6", "FF c", "FF eta", "FF phi", "FF d0", "FF z0"]
    nice = ["hit 1\n(inner)", "hit 2", "hit 3", "hit 4", "hit 5", "hit 6\n(outer)", "FF $c$", r"FF $\eta$", r"FF $\phi$", "FF $d_0$", "FF $z_0$"]
    v = np.mean([[s["importance"][g]["d0"] for g in groups] for s in run("64x64")["seeds"] if "importance" in s], axis=0)
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.bar(range(len(groups)), v, color=["#0072B2"] * 6 + ["#D55E00"] * 5)
    ax.set_xticks(range(len(groups)), nice)
    ax.set_ylabel(r"$d_0$ RMSE increase when scrambled [$\mu$m]")
    ax.set_title(r"Permutation importance, 64×64 on all 35 inputs ($d_0$)")
    grid(ax)
    fig.savefig(PLOTS / "importance.png", dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------- measuring-mode d0 (flat +-2 mm prior, hls4ml/summary)
sys.path.insert(0, str(OUTER / "hls4ml" / "summary"))
D0_NET = ("ff_hitfeat", "32x32")  # the d0 net the deck recommends
SUMMARY = OUTER / "hls4ml" / "summary"


def measuring_plots():
    import torch
    from analyze import FIXED, forward
    from displaced_eval import RUNS, W, samples
    from train import load
    D = samples(D0_NET[0])
    b = D["bundle"]
    sd = torch.load(RUNS / "results" / f"nll_direct_{D0_NET[1]}_{D0_NET[0]}_d0_disp{W}_seed42.pt")
    # prompt-trained 8x8 (the old deck's d0 net), on the same tracks; it standardizes with its own (prompt) stats
    _, _, _, bp = load("direct", "ff_only", cols=[0, 1, 2, 3, 4])
    sd_old = torch.load(RUNS / "results" / "nll_direct_8x8_ff_only_split_c-eta-phi-d0-z0_seed42.pt")
    Dff = samples("ff_only")
    out, nice = {}, f"{D0_NET[1].replace('x', '×')} NN + hit features"
    for k in ("disp", "prompt"):
        mu, lv = forward(sd, D[k]["x"], FIXED)
        x_old = ((Dff[k]["x"] * Dff["bundle"].x_std + Dff["bundle"].x_mean) - bp.x_mean) / bp.x_std
        mu_old, _ = forward(sd_old, x_old, FIXED)
        out[k] = dict(true=D[k]["true"], ff=D[k]["ff"], nn=(mu[:, 0] * b.y_std[0] + b.y_mean[0]) * 1e4,
                      sigma=np.exp(0.5 * lv[:, 0]) * b.y_std[0] * 1e4, old=(mu_old[:, 3] * bp.y_std[3] + bp.y_mean[3]) * 1e4)
    P = dict(pt=D["pt"], eta=D["eta"])
    slope = lambda p, t: np.cov(p, t)[0, 1] / np.var(t, ddof=1)

    # 1. old vs new: predicted vs true on displaced and prompt test tracks
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for i, (key, name) in enumerate((("old", "8×8 NN trained on prompt muons (old)"), ("nn", f"{nice}, trained flat ±2 mm (new)"))):
        for j, (k, lim, tag) in enumerate((("disp", W, "displaced test tracks"), ("prompt", 40, "prompt test tracks (zoom)"))):
            a, t, p = ax[i, j], out[k]["true"], out[k][key]
            # zoom: 35 bins, the output LSB is 1.13 um and 1 um bins alias into empty stripes
            a.hist2d(t, np.clip(p, -lim, lim), bins=80 if lim > 100 else 35, range=[[-lim, lim], [-lim, lim]], cmap="Blues", cmin=1,
                     norm=matplotlib.colors.LogNorm(), rasterized=True)
            a.plot([-lim, lim], [-lim, lim], "k--", lw=1)
            a.set_title(f"{name}\n{tag}: slope {slope(p, t):.2f}, r {np.corrcoef(p, t)[0, 1]:.2f}", fontsize=9)
            a.set_xlabel(r"true $d_0$ [$\mu$m]")
            a.set_ylabel(r"predicted $d_0$ [$\mu$m]")
            a.set_aspect("equal")
            grid(a)
    fig.savefig(PLOTS / "d0_old_vs_new_scatter.png", dpi=240)
    plt.close(fig)

    # 2. resolution vs eta by pT, same style as the old slides
    um = r"[$\mu$m]"
    for k, tag in (("disp", "displaced (flat ±2 mm)"), ("prompt", "prompt")):
        ff_rows, nn_rows = binned(P, out[k]["ff"] - out[k]["true"], "measured"), binned(P, out[k]["nn"] - out[k]["true"], "measured")
        plot_by_pt(ff_rows, (0.7, 3000), rf"Measured FastFit residual SD $\hat\sigma_{{d_0}}$ {um}",
                   rf"FastFit measured $d_0$ resolution — {tag} test tracks", f"d0_{k}_fastfit_measured.png")
        plot_by_pt(nn_rows, (0.7, 3000), rf"Measured NN residual SD $\hat\sigma_{{d_0}}$ {um}",
                   rf"{nice} measured $d_0$ resolution — {tag} test tracks", f"d0_{k}_nn_measured.png")
        if k == "disp":
            pred_rows = binned(P, out[k]["sigma"], "predicted")
            plot_by_pt(pred_rows, (0.7, 3000), rf"NN predicted $\sqrt{{\langle\sigma_{{d_0}}^2\rangle}}$ {um}",
                       rf"{nice} predicted $d_0$ sigma — {tag} test tracks", "d0_disp_nn_predicted.png")
            plot_parity(pred_rows, nn_rows, (5, 3000), r"$\mu$m", rf"{nice}: predicted vs measured $d_0$ sigma (displaced)",
                        "d0_disp_parity.png")
    e, s = out["disp"]["nn"] - out["disp"]["true"], out["disp"]["sigma"]
    st = json.loads((PLOTS / "stats.json").read_text())
    st["d0_disp_cov"] = (float(np.mean(np.abs(e) < s)), float(np.mean(np.abs(e) < 2 * s)))
    (PLOTS / "stats.json").write_text(json.dumps(st, indent=1))
    print("displaced coverage", st["d0_disp_cov"])


def scan_plots():
    """Size and bit-width scans from hls4ml/summary/size_quant.py and hits_circle_fit.py."""
    Q = json.loads((SUMMARY / "tables" / "size_quant.json").read_text())
    col = {"ff_only": "#D55E00", "ff_hitfeat": "#0072B2"}
    nice = {"ff_only": "5 FastFit inputs", "ff_hitfeat": "FastFit + hit features (18 inputs)"}
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for inputs, m in (("ff_only", "s"), ("ff_hitfeat", "o")):
        rr = sorted((r for r in Q["rows"] if r["inputs"] == inputs and r["arch"].count("x") == 1), key=lambda r: r["dsp"])
        for key, ls, lab in (("disp_core", "-", "all η"), ("disp_core_barrel", "--", "barrel |η|<0.9")):
            y = np.array([r["prec"]["ref"][key] for r in rr])
            ax.errorbar([r["dsp"] for r in rr], y[:, 0], yerr=y[:, 1], fmt=m + ls, color=col[inputs], lw=1.8, ms=5, capsize=2.3,
                        label=f"{nice[inputs]}, {lab}")
            for r, v in zip(rr, y[:, 0]):
                ax.annotate(r["arch"].replace("x", "×"), (r["dsp"], v), textcoords="offset points", xytext=(4, 4), fontsize=7,
                            color=col[inputs])
    for key, ls in (("disp_core", "-"), ("disp_core_barrel", "--")):
        ax.axhline(Q["fastfit"][key], color="0.3", ls=ls, lw=1.2)
    ax.text(7, Q["fastfit"]["disp_core"] * 1.02, "FastFit, all η", fontsize=8, color="0.3")
    ax.text(7, Q["fastfit"]["disp_core_barrel"] * 1.02, "FastFit, barrel", fontsize=8, color="0.3")
    ax.axvline(BUDGET_DSP, color="0.55", ls="--", lw=0.9)
    ax.text(BUDGET_DSP * 0.93, 36, "NN budget\n≈2k DSP", fontsize=8, color="0.4", ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6, 3e4)
    ax.set_ylim(10, 60)
    ax.set_xlabel("DSPs for the d0 net  (fixed point 18/18/20 bit)")
    ax.set_ylabel(r"core width of $d_0$ error [$\mu$m]  (displaced test tracks)")
    ax.set_title(r"Size scan, measuring $d_0$ (trained flat ±2 mm, mean ± SD of 3 seeds)")
    grid(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=8)
    fig.savefig(PLOTS / "size_scan.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    r = next(r for r in Q["rows"] if (r["inputs"], r["arch"]) == D0_NET)
    fl = r["prec"]["float"]["disp_core_barrel"][0]
    for k, lab, c, m in (("all", "all three", "k", "o"), ("inp", "inputs only", "#0072B2", "s"), ("wgt", "weights only", "#009E73", "^"),
                         ("act", "activations only", "#CC79A7", "D")):
        y = [r["prec"][f"{k}{w}"]["disp_core_barrel"][0] for w in Q["widths"]]
        ax.plot(Q["widths"], y, m + "-", color=c, lw=1.8, ms=5, label=lab)
    ax.axhline(fl, color="0.3", ls=":", lw=1.4)
    ax.text(Q["widths"][0], fl * 0.97, "float", fontsize=8, color="0.3", va="top")
    ax.axhline(r["prec"]["ref"]["disp_core_barrel"][0], color="#D55E00", ls="--", lw=1)
    ax.text(Q["widths"][-1], r["prec"]["ref"]["disp_core_barrel"][0] * 1.02, "current 18/18/20", fontsize=8, color="#D55E00", ha="right")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"bit width W of ap_fixed<W, I>   (I = 6 inputs, 4 weights, 6 activations; the rest float)")
    ax.set_ylabel(r"barrel core width of $d_0$ error [$\mu$m]")
    ax.set_title(f"Quantization, {D0_NET[1].replace('x', '×')} NN + hit features, seeds 42/1337/2024")
    grid(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.88", fontsize=9)
    fig.savefig(PLOTS / "quant_scan.png", dpi=240)
    plt.close(fig)

    H = json.loads((SUMMARY / "tables" / "hits_circle_fit.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    p = [h["params"] for h in H["rows"]]
    ax.plot(p, [h["copy_err"] for h in H["rows"]], "o-", color="#0072B2", lw=1.8, ms=6, label="NN − FastFit $d_0$, all η")
    ax.plot(p, [h["copy_err_barrel"] for h in H["rows"]], "s-", color="#E69F00", lw=1.8, ms=6, label="NN − FastFit $d_0$, barrel")
    ax.axhline(H["ref"]["ff_core"], color="#0072B2", ls=":", lw=1.4)
    ax.axhline(H["ref"]["ff_core_barrel"], color="#E69F00", ls=":", lw=1.4)
    ax.text(p[0], H["ref"]["ff_core"] * 1.05, "FastFit's own error (all η)", fontsize=8, color="#0072B2")
    ax.text(p[0], H["ref"]["ff_core_barrel"] * 1.05, "FastFit's own error (barrel)", fontsize=8, color="#E69F00")
    for h in H["rows"]:
        ax.annotate(h["arch"].replace("x", "×"), (h["params"], h["copy_err"]), textcoords="offset points", xytext=(4, 6), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5, 100)
    ax.set_xlabel("NN parameters (MLP on the 6 raw hits only)")
    ax.set_ylabel(r"core width of NN − FastFit $d_0$ [$\mu$m]")
    ax.set_title(r"Raw hits: no MLP size learns the circle fit (trained to copy FastFit $d_0$)")
    grid(ax)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="0.88", fontsize=9)
    fig.savefig(PLOTS / "hits_raw_circle_fit.png", dpi=240)
    plt.close(fig)


def phi_plots():
    """phi core width vs eta on displaced and prompt test tracks: FastFit, prompt-trained 8x8 (old deck), flat-trained nets."""
    import torch
    from analyze import FIXED, forward
    from displaced_eval import RUNS, W
    from train import load
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    _, _, _, bp = load("direct", "ff_only", cols=[0, 1, 2, 3, 4])
    old = torch.load(RUNS / "results" / "nll_direct_8x8_ff_only_split_c-eta-phi-d0-z0_seed42.pt")
    nets = [("ff_only", "8x8", "8×8 NN, 5 FastFit, trained flat ±2 mm"), ("ff_hitfeat", "16x16", "16×16 NN + hit features, trained flat ±2 mm")]
    curves = {}
    for inputs, arch, name in nets:
        sd = torch.load(RUNS / "results" / f"nll_direct_{arch}_{inputs}_phi_disp{W}_seed42.pt")
        for k, disp in (("disp", W), ("prompt", 0)):
            a, _, va, _ = load("direct", inputs, cols=[2], displace=disp)
            _, _, _, bd = load("direct", inputs, cols=[2], displace=W)  # the flat-trained net's own standardization
            x = (a["x_full"][va] - bd.x_mean) / bd.x_std
            mu, _ = forward(sd, x.astype(np.float64), FIXED)
            t, ff = a["y_truth"][va][:, 2], a["fast_fit"][va][:, 2]
            curves[(name, k)] = wrap(ff + mu[:, 0] * bd.y_std[0] + bd.y_mean[0] - t) * 1e3
            curves[("FastFit", k)] = wrap(ff - t) * 1e3
            if inputs == "ff_only":
                xo = (a["x_full"][va] - bp.x_mean) / bp.x_std
                mo, _ = forward(old, xo.astype(np.float64), FIXED)
                curves[("8×8 NN, 5 FastFit, trained prompt (old)", k)] = wrap(ff + mo[:, 2] * bp.y_std[2] + bp.y_mean[2] - t) * 1e3
            eta = a["abs_eta"][va]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    names = ["FastFit", "8×8 NN, 5 FastFit, trained prompt (old)"] + [n for _, _, n in nets]
    for name, c, m in zip(names, ("0.35", "#D55E00", "#009E73", "#0072B2"), ("o", "^", "s", "D")):
        for k, ls, tag in (("disp", "-", "displaced"), ("prompt", "--", "prompt")):
            x, y = [], []
            for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
                sel = (eta >= lo) & (eta < hi)
                if sel.sum() >= MIN_TRACKS:
                    x.append((lo + hi) / 2)
                    y.append(s68(curves[(name, k)][sel]))
            ax.plot(x, y, m + ls, color=c, lw=1.8, ms=5, label=f"{name} · {tag}")
    eta_axes(ax, (0.02, 30), r"core width of $\phi$ error [mrad]", r"$\phi$: the old 2–3× gain was the prompt prior too")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.88", fontsize=7.5, ncol=2)
    fig.savefig(PLOTS / "phi_disp_vs_prompt.png", dpi=240)
    plt.close(fig)
    summ = {f"{n} | {k}": [float(s68(curves[(n, k)])), float(s68(curves[(n, k)][eta < 0.9]))] for n in names for k in ("disp", "prompt")}
    st = json.loads((PLOTS / "stats.json").read_text())
    st["phi_core_mrad_all_barrel"] = summ
    (PLOTS / "stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(summ, indent=1))


FEAT_NICE = {"ff_only": "5 FastFit", "ff_kernel": "5 FastFit + kernel maps", "ff_hitfeat": "FastFit + hit features (baseline)",
             "hf_kernel": "+ kernel maps of c, η", "hf_fitq_zres": "+ fit quality, z residuals", "hf_loo": "+ leave-one-out d0", "hf_taubin": "+ Taubin circle fit", "hf_clean": "+ all of the above"}


def feature_plots():
    """Input-information scan from hls4ml/summary/features_eval.py."""
    F = json.loads((SUMMARY / "tables" / "features.json").read_text())
    sets = list(FEAT_NICE)
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), layout="constrained", sharey=True)
    y = -np.arange(len(sets))
    for ax, k, ref, tag in ((axes[0], 0, 51.07, "all η"), (axes[1], 1, 16.30, "barrel |η|<0.9")):
        for arch, c, m, off in (("8x8", "#E69F00", "s", 0.2), ("16x16", "#009E73", "^", 0.0), ("32x32", "#0072B2", "o", -0.2)):
            pts = [(y[i] + off, r["mean"][k], r["sd"][k]) for i, n in enumerate(sets) for r in F["rows"] if (r["inputs"], r["arch"]) == (n, arch)]
            yy, xx, ee = np.array(pts).T
            ax.errorbar(xx, yy, xerr=ee, fmt=m, color=c, ms=6, capsize=2.5, label=arch.replace("x", "×"))
        base = next(r["mean"][k] for r in F["rows"] if (r["inputs"], r["arch"]) == ("ff_hitfeat", "32x32"))
        ax.axvline(base, color="#0072B2", ls=":", lw=1.2)
        ax.set_title(f"{tag}  (FastFit alone: {ref:.1f} µm)", fontsize=10)
        ax.set_xlabel(r"core width of $d_0$ error [$\mu$m], displaced test")
        grid(ax)
    axes[0].set_yticks(y, [FEAT_NICE[n] for n in sets])
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=9)
    fig.suptitle(r"More track information for the $d_0$ net (trained flat ±2 mm, mean ± SD of 3 seeds)")
    fig.savefig(PLOTS / "features_scan.png", dpi=240)
    plt.close(fig)

    imp = F["importance"]
    names = list(imp)
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    x = np.arange(len(names))
    ax.bar(x - 0.2, [imp[n][0] for n in names], 0.4, color="#0072B2", label="all η")
    ax.bar(x + 0.2, [imp[n][1] for n in names], 0.4, color="#E69F00", label="barrel |η|<0.9")
    ax.set_xticks(x, [n.replace("tf ", "") for n in names], rotation=30, ha="right")
    ax.set_yscale("symlog", linthresh=0.3)
    ax.set_ylabel(r"$d_0$ core width increase when scrambled [$\mu$m]")
    ax.set_title(r"Which inputs the 32×32 all-features $d_0$ net uses (permutation importance, displaced test)")
    grid(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="0.88", fontsize=9)
    fig.savefig(PLOTS / "features_importance.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    model_plots()
    per_track(predictions(42))
    measuring_plots()
    scan_plots()
    phi_plots()
    feature_plots()
    print("plots in", PLOTS)
