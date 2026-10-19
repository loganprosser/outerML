"""Plots + table for summary.tex from small-NN/z0d0_64x64/results/{summary,bdt_sweep,bdt_sweep_ff}.json.

Run (torch venv; only needs numpy + matplotlib), from this directory:
  ../../../SimToRecoDL/venv/bin/python make_plots.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "small-NN" / "z0d0_64x64" / "results"
(HERE / "plots").mkdir(exist_ok=True)
(HERE / "tables").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

S = json.loads((RES / "summary.json").read_text())
CM = S["cost_model"]
BDT = json.loads((RES / "bdt_sweep.json").read_text())
BDT_FF = json.loads((RES / "bdt_sweep_ff.json").read_text())
BDT_FF_BIG = json.loads((RES / "bdt_sweep_ff_big.json").read_text())
VU13P_LUT = 1_728_000
ZERO_D0, FF_Z0_MED, FF_Z0_RMSE = 8.93, 201.7, 630.3  # zero predictor / FastFit on the same 12,126 tracks


def run(arch, inputs="all", frame="canonical", band="overall", split=False):
    key = (arch, inputs, frame, band, split)
    return next((r for r in S["runs"] if (r["arch"], r["inputs"], r["frame"], r["band"], r["split"]) == key), None)


def stat(r, key, kind="fixed"):
    v = np.array([s[kind][key] for s in r["seeds"]])
    return v.mean(), v.min(), v.max()


def pct_dsp(r):
    return 100 * r["dsp"] / CM["vu13p_dsp"]


# ---------------------------------------------------------------- 1. cost vs accuracy
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
families = [
    ("NN, 35 inputs (hits + FastFit)", "all", ["8x8", "16x16", "32x16", "32x32", "48x48", "64x64", "128x64"], False, "C0", "o"),
    ("NN, 5 FastFit inputs", "ff_only", ["8x8", "16x16", "32x32", "64x64"], False, "C3", "s"),
    ("2 NNs ($d_0$, $z_0$), 5 FastFit inputs", "ff_only", ["4x4", "8x8", "16x16", "32x32"], True, "C4", "D"),
]
for ax, key, ylab in ((axes[0], "d0_rmse", r"$d_0$ RMSE [$\mu$m]"), (axes[1], "z0_med", r"$z_0$ median $|$error$|$ [$\mu$m]")):
    for label, inputs, archs, split, c, m in families:
        rows = sorted((r for a in archs if (r := run(a, inputs, split=split))), key=pct_dsp)
        x = [pct_dsp(r) for r in rows]
        mean, lo, hi = np.array([stat(r, key) for r in rows]).T
        ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], color=c, marker=m, ms=4, lw=1.2, capsize=2, label=label)
        for xi, yi, r in zip(x, mean, rows) if key == "d0_rmse" else ():
            ax.annotate(r["arch"].replace("x", "×"), (xi, yi), textcoords="offset points", xytext=(3, 3), fontsize=6, color=c)
    for rows, c, label in ((BDT, "C2", "BDT, 35 inputs"), (BDT_FF, "C1", "BDT, 5 inputs (FastFit only)")):
        ax.scatter([100 * b["luts"] / VU13P_LUT for b in rows], [b[f"{key}_q"] for b in rows],
                   s=10, color=c, alpha=0.6, marker="^", label=label, zorder=0)
    ax.axvline(100 * 2000 / CM["vu13p_dsp"], color="grey", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("% of one VU13P  (NN: DSPs, BDT: LUTs)")
    ax.set_ylabel(ylab)
axes[0].axhline(ZERO_D0, color="k", ls="--", lw=0.8)
axes[0].text(0.012, ZERO_D0 + 0.02, "predict $d_0=0$", fontsize=7)
axes[0].text(100 * 2000 / CM["vu13p_dsp"] * 1.07, 8.85, "NN budget\n≈2k DSP", fontsize=6, color="grey")
axes[0].set_ylim(8.25, 9.05)
axes[1].set_ylim(43, 49)
axes[1].text(0.1, 48.6, f"FastFit alone: {FF_Z0_MED:.0f} µm (off scale)", fontsize=7)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(HERE / "plots" / "cost_vs_accuracy.pdf"); fig.savefig(HERE / "plots" / "cost_vs_accuracy.png", dpi=110)

# ---------------------------------------------------------------- 1b. scaling, FastFit inputs only
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
nn_fams = [("2 NNs ($d_0$, $z_0$)", True, ["4x4", "8x8", "16x16", "32x32", "64x64", "128x128", "256x128", "64x64x64"], "C4", "D"),
           ("1 shared NN", False, ["8x8", "16x16", "32x32", "64x64", "128x128", "256x128"], "C3", "s")]
bdt_all = BDT_FF + BDT_FF_BIG
for ax, key, ylab in ((axes[0], "d0_rmse", r"$d_0$ RMSE [$\mu$m]"), (axes[1], "z0_med", r"$z_0$ median $|$error$|$ [$\mu$m]")):
    for label, split, archs, c, m in nn_fams:
        rows = sorted((r for a in archs if (r := run(a, "ff_only", split=split))), key=pct_dsp)
        mean, lo, hi = np.array([stat(r, key) for r in rows]).T
        ax.errorbar([pct_dsp(r) for r in rows], mean, yerr=[mean - lo, hi - mean], color=c, marker=m, ms=4, lw=1.2,
                    capsize=2, label=f"NN: {label}, % DSPs")
        for r, yi in zip(rows, mean) if key == "d0_rmse" else ():
            if r["arch"] in ("4x4", "8x8", "32x32", "256x128", "64x64x64") or not split and r["arch"] == "16x16":
                ax.annotate(r["arch"].replace("x", "×"), (pct_dsp(r), yi), textcoords="offset points",
                            xytext=(-4, -9) if split else (4, 3), ha="right" if split else "left", fontsize=6, color=c)
    for d, c in zip((2, 3, 4, 6, 8), ("#fdd49e", "#fdbb84", "#fc8d59", "#e34a33", "#b30000")):
        rows = sorted((b for b in bdt_all if b["depth"] == d), key=lambda b: b["trees"])
        ax.plot([100 * b["luts"] / VU13P_LUT for b in rows], [b[f"{key}_q"] for b in rows], color=c, marker="^", ms=3,
                lw=1, label=f"BDT depth {d}, 25–1600 trees, % LUTs")
    ax.axvline(100, color="k", lw=0.8)
    ax.axvline(100 * 2000 / CM["vu13p_dsp"], color="grey", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("% of one VU13P")
    ax.set_ylabel(ylab)
axes[0].axhline(ZERO_D0, color="k", ls="--", lw=0.8)
axes[0].text(0.012, ZERO_D0 + 0.02, "predict $d_0=0$", fontsize=7)
for ax in axes:
    ax.text(100 * 1.1, 0.03, "whole\nchip", fontsize=6, transform=ax.get_xaxis_transform())
    ax.text(100 * 2000 / CM["vu13p_dsp"] * 0.92, 0.6, "NN budget\n≈2k DSP", fontsize=6, color="grey", ha="right",
            transform=ax.get_xaxis_transform())
axes[0].set_ylim(8.2, 9.1)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.savefig(HERE / "plots" / "scaling_ff.pdf"); fig.savefig(HERE / "plots" / "scaling_ff.png", dpi=110)

# ---------------------------------------------------------------- 2. what changes the answer
variants = [
    ("Inputs (64×64)", [
        ("all 35", run("64x64")), ("no $r$", run("64x64", "no_r")), ("no hit masks", run("64x64", "no_mask")),
        (r"no FastFit $c,\eta$", run("64x64", "no_ff_c_eta")), ("hits 1–3 + FastFit", run("64x64", "inner3_ff")),
        ("hits 4–6 + FastFit", run("64x64", "outer3_ff")), ("hit $xyz$ + FastFit $\\phi,d_0,z_0$ (21)", run("64x64", "lean")),
        ("hits only (30)", run("64x64", "hits_only")), ("FastFit only (5)", run("64x64", "ff_only"))]),
    ("FastFit subsets (32×32)", [
        (r"$c,\eta,\phi,d_0,z_0$", run("32x32", "ff_only")), (r"$c,\eta,d_0,z_0$", run("32x32", "ff_no_phi")),
        (r"$c,d_0,z_0$", run("32x32", "ff_c_d0_z0")), (r"$d_0,z_0$", run("32x32", "ff_d0_z0"))]),
    (r"$\phi$ frame", [
        ("per-track (first hit), 64×64", run("64x64")), ("nonant-local, 64×64", run("64x64", frame="nonant")),
        ("global, 64×64", run("64x64", frame="global")),
        ("per-track, FastFit-only 32×32", run("32x32", "ff_only")),
        ("nonant-local, FastFit-only 32×32", run("32x32", "ff_only", frame="nonant"))]),
    (r"$\eta$ slicing", [("one 64×64 net", run("64x64")), ("3 nets, one per band", run("64x64", band="eta-sliced (3 nets)"))]),
    ("One shared net vs. two", [
        ("shared 8×8, FastFit only", run("8x8", "ff_only")), ("two 8×8, FastFit only", run("8x8", "ff_only", split=True)),
        ("shared 16×16, FastFit only", run("16x16", "ff_only")), ("two 16×16, FastFit only", run("16x16", "ff_only", split=True)),
        ("shared 16×16, 35 inputs", run("16x16")), ("two 16×16, 35 inputs", run("16x16", split=True))]),
]
labels, rows = [], []
for head, items in variants:
    labels.append(head)
    rows.append(None)  # header row
    for lab, r in items:
        if r is not None:
            labels.append(lab)
            rows.append(r)
heads = [i for i, r in enumerate(rows) if r is None]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.19 * len(labels) + 0.8), sharey=True)
y = -np.arange(len(labels))
for ax, key, ref, xl in ((axes[0], "d0_rmse", ZERO_D0, r"$d_0$ RMSE [$\mu$m]"), (axes[1], "z0_med", None, r"$z_0$ median $|$err$|$ [$\mu$m]")):
    keep = [i for i, r in enumerate(rows) if r is not None]
    mean, lo, hi = np.array([stat(rows[i], key) for i in keep]).T
    ax.errorbar(mean, y[keep], xerr=[mean - lo, hi - mean], fmt="o", ms=3.5, color="C0", capsize=2)
    if ref:
        ax.axvline(ref, color="k", ls="--", lw=0.8)
        ax.text(ref, 0.8, " predict 0", fontsize=6, va="bottom")
    for i in heads[1:]:
        ax.axhline(-i + 0.5, color="grey", lw=0.5)
    ax.set_xlabel(xl)
axes[0].set_xlim(8.2, 9.1)
axes[0].set_yticks(y, labels, fontsize=7)
for i in heads:
    axes[0].get_yticklabels()[i].set_fontweight("bold")
axes[0].tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(HERE / "plots" / "variants.pdf"); fig.savefig(HERE / "plots" / "variants.png", dpi=110)

# ---------------------------------------------------------------- 3. importance
groups = ["hit1", "hit2", "hit3", "hit4", "hit5", "hit6", "FF c", "FF eta", "FF phi", "FF d0", "FF z0"]
nice = ["hit 1\n(inner)", "hit 2", "hit 3", "hit 4", "hit 5", "hit 6\n(outer)", "FF $c$", r"FF $\eta$", r"FF $\phi$", "FF $d_0$", "FF $z_0$"]
nn = run("64x64")
bdt_imp = next(b["importance"] for b in BDT if "importance" in b)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
xx = np.arange(len(groups))
for ax, k, title in ((axes[0], "d0", r"$d_0$"), (axes[1], "z0", r"$z_0$")):
    nn_v = np.mean([[s["importance"][g][k] for g in groups] for s in nn["seeds"] if "importance" in s], axis=0)
    bd_v = np.array([bdt_imp[g][k] for g in groups])
    ax.bar(xx - 0.2, nn_v / nn_v.max(), 0.4, label="NN 64×64", color="C0")
    ax.bar(xx + 0.2, bd_v / bd_v.max(), 0.4, label="BDT 200×depth 4", color="C2")
    ax.set_xticks(xx, nice, fontsize=6)
    ax.set_title(f"{title}: accuracy lost when the input is scrambled", fontsize=8)
    ax.set_ylabel("relative importance")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(HERE / "plots" / "importance.pdf"); fig.savefig(HERE / "plots" / "importance.png", dpi=110)

# ---------------------------------------------------------------- 4. per |eta| band
B = S["baselines"]["zero_d0_fastfit_z0"]
bands = ["barrel", "transition", "endcap"]
blabels = ["barrel\n$|\\eta|<0.9$", "transition\n$0.9-2.2$", "endcap\n$2.2-2.8$"]
series = [("predict 0 / FastFit $z_0$", None, "0.6"), ("NN 64×64, 35 inputs", run("64x64"), "C0"),
          ("2 NNs 8×8, 5 FastFit inputs", run("8x8", "ff_only", split=True), "C4")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
xx = np.arange(3)
for ax, k, yl in ((axes[0], "d0_rmse", r"$d_0$ RMSE [$\mu$m]"), (axes[1], "z0_med", r"$z_0$ median $|$err$|$ [$\mu$m]")):
    for j, (lab, r, c) in enumerate(series):
        v = [B[f"{k}_{b}"] if r is None else np.mean([s["fixed"][f"{k}_{b}"] for s in r["seeds"]]) for b in bands]
        bars = ax.bar(xx + (j - 1) * 0.27, v, 0.27, color=c, label=lab)
        ax.bar_label(bars, fmt="%.1f" if k == "d0_rmse" else "%.0f", fontsize=6)
    ax.set_xticks(xx, blabels, fontsize=7)
    ax.set_ylabel(yl)
axes[1].set_yscale("log")
axes[0].set_ylim(6.5, 10)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "plots" / "bands.pdf"); fig.savefig(HERE / "plots" / "bands.png", dpi=110)

# ---------------------------------------------------------------- table
def bdt_row(rows, t, d):
    return next(b for b in rows if (b["trees"], b["depth"]) == (t, d))


lines = []
for name, r in (("NN 64×64, 35 inputs (last study)", run("64x64")),
                ("NN 32×32, 5 FastFit inputs", run("32x32", "ff_only")),
                ("2 NNs 16×16, 5 FastFit inputs", run("16x16", "ff_only", split=True)),
                ("2 NNs 8×8, 5 FastFit inputs", run("8x8", "ff_only", split=True)),
                ("2 NNs 4×4, 5 FastFit inputs", run("4x4", "ff_only", split=True))):
    if r is None:
        continue
    d0, _, _ = stat(r, "d0_rmse")
    rr, _, _ = stat(r, "d0_r")
    zm, _, _ = stat(r, "z0_med")
    zg, _, _ = stat(r, "z0_rmse_gated")
    lines.append(f"{name} & {r['dsp']:,} DSP ({pct_dsp(r):.1f}\\%) & {d0:.2f} & {rr:.2f} & {zm:.1f} & {zg:.0f} \\\\")
lines.append(r"\midrule")
for name, rows, (t, d) in (("BDT 50 trees, depth 3, 35 inputs", BDT, (50, 3)), ("BDT 50 trees, depth 3, 5 FastFit inputs", BDT_FF, (50, 3)),
                            ("BDT 100 trees, depth 4, 5 FastFit inputs", BDT_FF, (100, 4))):
    b = bdt_row(rows, t, d)
    lines.append(f"{name} & $\\approx${b['luts']/1e3:.0f}k LUT ({100*b['luts']/VU13P_LUT:.1f}\\%), 0 DSP & "
                 f"{b['d0_rmse_q']:.2f} & {b['d0_r_q']:.2f} & {b['z0_med_q']:.1f} & {b['z0_rmse_q']:.0f}$^\\dagger$ \\\\")
(HERE / "tables" / "main.tex").write_text("\n".join(lines).replace("×", r"$\times$") + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------- z0 per-|eta| table (from small-NN/eta-vs-param/plot_small_nn_vs_eta.py)
import csv  # noqa: E402
Z0 = list(csv.DictReader((HERE.parents[1] / "small-NN" / "eta-vs-param" / "plots" / "small_nn" / "z0_by_eta.csv").open()))
(HERE / "tables" / "z0.tex").write_text("".join(
    f"{float(r['abs_eta_low']):.1f}--{float(r['abs_eta_high']):.1f} & {r['n_tracks']} & {r['n_10gev']} & {r['n_100gev']} & "
    + " & ".join(f"{float(r[f'{k}_median_abs']):.0f}" for k in ("fastfit", "shifted", "nn")) + " & "
    + " & ".join(f"{float(r[f'{k}_s68']):.0f}" for k in ("fastfit", "shifted", "nn")) + " \\\\\n" for r in Z0))
