"""Stage 7b: the deck's figures from reco hits, per sample (styles of hits-deck/make_plots.py: pT-group colours and markers).
  res_<param>_<sample>.png : 1σ resolution per true |eta| bin of 0.2, one line per pT group; panels FastFit (lower clusters) | robust fit
                             (lower clusters) | robust fit (stubs: own for the muon gun, road-picked for ttbar PU200)
  corr_<param>_<sample>.png: predicted vs true per pT group, robust fit on stubs
  err_<sample>.png         : error distributions (log), FastFit vs robust fit on stubs, d0 and z0
Run on lnx4555 from claude_autorun/outerML/hls4ml/reco/reco-pipeline:  PYTHONPATH=../../../small-NN ../../../../venv/bin/python plots.py muongun
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb  # noqa: E402

import config as CFG  # noqa: E402
import evaluate as EV  # noqa: E402

COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")  # hits-deck/make_plots.py
MARKERS = ("o", "s", "^", "D", "P")
LABEL = dict(d0=(r"$d_0$", "µm", 1), z0=(r"$z_0$", "mm", 1e-3), phi=(r"$\phi$", "mrad", 1), pt=(r"$p_T$", "%", 1), eta=(r"$\eta$", r"$10^{-4}$", 1))


def group_label(lo, hi):
    return rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T$ {lo:g}–{hi:g} GeV"


def res_plot(N, sample, stub_key):
    edges = EV.GROUPS[sample]
    panels = (("lower ff", "FastFit, lower clusters"), ("lower rob", "robust fit, lower clusters"), (f"{stub_key} rob", f"robust fit, {stub_key} stubs"))
    for t, (sym, unit, k) in LABEL.items():
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained", sharey=True)
        for a, (key, title) in zip(ax, panels):
            for g, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                rows = [r for r in N[key][t][f"pT {lo:g}-{hi:g} by eta"] if r.get("n", 0) >= 20]
                if rows:
                    a.plot([r["eta"] for r in rows], [r["res"] * k for r in rows], MARKERS[g] + "-", color=COLORS[g], ms=5, lw=1.6,
                           label=f"{group_label(lo, hi)} · N={sum(r['n'] for r in rows):,}")
            a.set(yscale="log", xlim=(0, 2.6), xlabel=r"true $|\eta|$", title=f"{title}: all {N[key][t]['all']['res'] * k:.3g} {unit}")
            a.grid(True, which="both", linestyle=":", color="0.8")
            a.spines[["top", "right"]].set_visible(False)
        ax[0].set_ylabel(f"{sym} 1σ resolution [{unit}]")
        ax[-1].legend(frameon=True, facecolor="white", edgecolor="0.88", fontsize=9, loc="upper left")
        fig.savefig(CFG.OUT / "plots" / f"res_{t}_{sample}.png", dpi=170)
        plt.close(fig)


def corr_plot(T, F, sample, stub_key):
    truth, pt = T["truth"], T["pt"]
    p = F[f"{stub_key}_rob"]
    true = dict(d0=1e4 * truth[:, 3], z0=10 * truth[:, 4], phi=1e3 * truth[:, 2], pt=pt, eta=truth[:, 1])
    pred = dict(d0=1e4 * p[:, 3], z0=10 * p[:, 4], phi=1e3 * p[:, 2], pt=1 / np.abs(p[:, 0]), eta=p[:, 1])
    unit = dict(d0="µm", z0="mm", phi="mrad", pt="GeV", eta="")
    for t in LABEL:
        fig, ax = plt.subplots(1, 5, figsize=(16, 3.5), layout="constrained")
        for g, (a, lo, hi) in enumerate(zip(ax, EV.GROUPS[sample][:-1], EV.GROUPS[sample][1:])):
            m = (pt >= lo) & (pt < hi) & np.isfinite(pred[t])
            if m.sum() < 20:
                a.set_visible(False)
                continue
            lim = np.percentile(np.abs(true[t][m]), 99.5) if t != "pt" else np.percentile(true[t][m], 99.5)
            r = (0, lim) if t == "pt" else (-lim, lim)
            c = np.array(to_rgb(COLORS[g]))
            a.hist2d(true[t][m], pred[t][m], bins=40, range=[r, r], norm=LogNorm(), cmap=LinearSegmentedColormap.from_list(f"g{g}", [0.8 + 0.2 * c, c, 0.55 * c]),
                     rasterized=True)
            a.plot(r, r, "k--", lw=0.8)
            a.set(aspect="equal", xlabel=f"true {LABEL[t][0]} [{unit[t]}]" if unit[t] else f"true {LABEL[t][0]}")
            a.set_title(group_label(lo, hi), color=c, fontsize=11)
            e = pred[t][m] - true[t][m]
            a.text(0.04, 0.96, f"1σ resolution {EV.s68(e):.3g} {unit[t]}\ntrue spread {np.std(true[t][m]):.3g} {unit[t]}\n{m.sum():,} tracks",
                   transform=a.transAxes, va="top", fontsize=9, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        ax[0].set_ylabel(f"predicted {LABEL[t][0]}")
        fig.savefig(CFG.OUT / "plots" / f"corr_{t}_{sample}.png", dpi=170)
        plt.close(fig)


def err_plot(T, F, sample, stub_key):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for a, (t, lim) in zip(ax, (("d0", 1500), ("z0", 15000))):
        bins = np.linspace(-lim, lim, 121)
        for key, lab, style in (("lower_ff", "FastFit, lower clusters", dict(histtype="stepfilled", color="0.7")),
                                (f"{stub_key}_rob", f"robust fit, {stub_key} stubs", dict(histtype="step", color="#0072B2", lw=1.8))):
            e = EV.errors(F[key], T["truth"])[t]
            e = e[np.isfinite(e)]
            a.hist(np.clip(e, -lim, lim), bins, label=f"{lab}: 1σ {EV.s68(e):.3g} µm, tails {100 * np.mean(np.abs(e - np.median(e)) > 3 * EV.s68(e)):.1f}%", **style)
        a.set(yscale="log", xlabel=f"{LABEL[t][0]} predicted − true [µm] (clipped at ±{lim})", ylabel="tracks")
        a.legend(frameon=False, fontsize=9.5)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(CFG.OUT / "plots" / f"err_{sample}.png", dpi=170)
    plt.close(fig)


def main():
    sample = sys.argv[1]
    (CFG.OUT / "plots").mkdir(exist_ok=True)
    N = json.loads((CFG.OUT / f"numbers_{sample}.json").read_text())["all"]
    T, F = np.load(CFG.OUT / f"tracks_{sample}.npz"), np.load(CFG.OUT / f"fits_{sample}.npz")
    stub_key = "road" if sample != "muongun" else "stubs"
    res_plot(N, sample, stub_key)
    corr_plot(T, F, sample, stub_key)
    err_plot(T, F, sample, stub_key)
    print("plots written to", CFG.OUT / "plots")


if __name__ == "__main__":
    main()
