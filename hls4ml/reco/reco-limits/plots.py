"""Figures and tables of reco-limits from limits.npz (and zbox.npz if present).
  res_vs_eta_<param>.png : 1 sigma resolution vs |eta| in the deck's five true-pT groups, every method and the Gaussian limit
  res_vs_pt.png          : 1 sigma resolution vs true pT, barrel and endcap
  ttbar_vs_pt.png        : ttbar PU200 (odd interactions): W and G fits vs the limits without and with scattering
  limits.json, tables/*.tex
1 sigma resolution = (P84.13 - P15.87) / 2 of estimate - truth; a limit's resolution = the same of one Gaussian draw per track with the
predicted sigma (40 draws per track).

Run on lnx4555 from outerML:  ../venv/bin/python hls4ml/reco/reco-limits/plots.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
L = np.load(HERE / "limits.npz")
T5 = ("d0", "z0", "phi", "pt", "eta")
FLOORS = ("low", "both", "cal", "cal+ms")
METHODS = (("fastfit_reco", "FastFit, reco hits", "#2a78d6", "o"), ("net_reco", "Deck nets retrained on reco hits", "#eb6834", "s"),
           ("fit_reco", "Robust fit + lookup table, reco hits", "#1baf7a", "^"), ("net_sim", "Deck nets, sim hits", "#eda100", "D"))
LIMIT = ("cal+ms", "Gaussian limit, reco hits (measured hit errors + scattering)")
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
UNIT = dict(d0=(1, r"$d_0$ [µm]"), z0=(1e-3, r"$z_0$ [mm]"), phi=(1, r"$\phi$ [mrad]"),
            pt=(1, r"$(p_{T}^{\rm pred} - p_{T}^{\rm true})/p_{T}^{\rm true}$ [%]"), eta=(1, r"$\eta$ [$10^{-4}$]"))
PT_GROUPS = ((0, 30), (30, 65), (65, 100), (100, 135), (135, np.inf))
PT_FINE = ((0, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 65), (65, 100), (100, 135), (135, np.inf))
ETA_EDGES = np.round(np.arange(0, 2.81, 0.2), 2)
MIN_N, DRAWS = 30, 40
rng = np.random.default_rng(0)
s68 = lambda e: float(np.diff(np.percentile(e[np.isfinite(e)], [15.87, 84.13]))[0] / 2) if np.isfinite(e).sum() >= MIN_N else np.nan
lim = lambda sig: s68((rng.normal(size=(DRAWS, len(sig))) * sig).ravel()) if np.isfinite(sig).sum() >= MIN_N else np.nan
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})

pt, aeta = L["mu_pt"], np.abs(L["mu_eta"])
err = {(m, t): L[f"mu_err|{m}|{t}"] for m, *_ in METHODS for t in T5} | {("fastfit_sim", t): L[f"mu_err|fastfit_sim|{t}"] for t in T5}
floor = {f: L[f"mu_floor|{f}"] for f in FLOORS}  # [N, 5]


def style(ax):
    num = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    some = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if v > 0 and round(v / 10 ** np.floor(np.log10(v))) in (2, 5) else "")
    if ax.get_yscale() == "log":
        ax.yaxis.set_major_formatter(num)
        ax.yaxis.set_minor_formatter(some)
    if ax.get_xscale() == "log":
        ax.xaxis.set_major_formatter(num)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(color=GRID, linewidth=0.7, which="major")
    ax.grid(color=GRID, linewidth=0.4, which="minor", alpha=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def series(ax, x, masks, t, scale):
    for m, lab, c, mk in METHODS:
        ax.plot(x, [scale * s68(err[m, t][k]) for k in masks], color=c, marker=mk, ms=5, lw=1.6, label=lab)
    ax.plot(x, [scale * lim(floor[LIMIT[0]][k, T5.index(t)]) for k in masks], color=INK, ls="--", lw=1.4, label=LIMIT[1])


def legend(fig, y):
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, y), fontsize=9.5, labelcolor=INK)


def vs_eta():
    x = (ETA_EDGES[:-1] + ETA_EDGES[1:]) / 2
    for t in T5:
        scale, label = UNIT[t]
        fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), sharey=True)
        for ax, (lo, hi) in zip(axes, PT_GROUPS):
            g = (pt >= lo) & (pt < hi)
            masks = [g & (aeta >= a) & (aeta < b) for a, b in zip(ETA_EDGES[:-1], ETA_EDGES[1:])]
            series(ax, x, masks, t, scale)
            ax.set_yscale("log")
            ax.set_title(f"true $p_T$ {lo:g}–{hi:g} GeV" if np.isfinite(hi) else f"true $p_T$ ≥ {lo:g} GeV", fontsize=10.5)
            ax.set_xlabel(r"true $|\eta|$")
            style(ax)
        axes[0].set_ylabel(f"1σ resolution, {label}")
        fig.suptitle(f"{label.split(' [')[0]}: 1σ resolution vs $|\\eta|$, 12,126 displaced muon test tracks", y=1.0, fontsize=12.5, color=INK)
        legend(fig, 0.93)
        fig.subplots_adjust(left=0.05, right=0.995, bottom=0.14, top=0.76, wspace=0.08)
        fig.savefig(HERE / f"res_vs_eta_{t}.png", dpi=170)
        plt.close(fig)


def vs_pt():
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.2))
    for r, (rname, rm) in enumerate((("barrel, |η| < 0.9", aeta < 0.9), ("endcap, |η| ≥ 0.9", aeta >= 0.9))):
        masks = [rm & (pt >= lo) & (pt < hi) for lo, hi in PT_FINE]
        x = [np.median(pt[k]) for k in masks]
        for ax, t in zip(axes[r], T5):
            scale, label = UNIT[t]
            series(ax, x, masks, t, scale)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{label}, {rname}", fontsize=10)
            ax.set_xlabel(r"true $p_T$ [GeV] (bin median)")
            style(ax)
        axes[r, 0].set_ylabel("1σ resolution")
    fig.suptitle("1σ resolution vs true $p_T$, 12,126 displaced muon test tracks", y=0.995, fontsize=12.5, color=INK)
    legend(fig, 0.955)
    fig.subplots_adjust(left=0.045, right=0.995, bottom=0.07, top=0.86, wspace=0.25, hspace=0.38)
    fig.savefig(HERE / "res_vs_pt.png", dpi=170)
    plt.close(fig)


def ttbar():
    tpt, teta = L["tt_pt"], np.abs(L["tt_eta"])
    bins = ((2, 3), (3, 5), (5, 20))
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.2))
    out = {}
    for r, (rname, rm) in enumerate((("barrel", teta < 0.9), ("endcap", teta >= 0.9))):
        masks = [rm & (tpt >= lo) & (tpt < hi) for lo, hi in bins]
        x = [np.median(tpt[k]) for k in masks]
        for ax, t in zip(axes[r], T5):
            scale, label = UNIT[t]
            i = T5.index(t)
            for m, lab, c, mk in (("W", "Weighted fit W (no scattering term)", "#2a78d6", "o"), ("G", "Fit with scattering kinks G", "#eb6834", "s")):
                y = [scale * s68(L[f"tt_err|{m}|{t}"][k]) for k in masks]
                ax.plot(x, y, color=c, marker=mk, ms=5, lw=1.6, label=lab)
                out[f"{rname}|{m}|{t}"] = y
            for f, lab, ls in (("both", "Gaussian limit, stated hit errors, no scattering", ":"), ("cal+ms", LIMIT[1], "--")):
                y = [scale * lim(L[f"tt_floor|{f}"][k, i]) for k in masks]
                ax.plot(x, y, color=INK, ls=ls, lw=1.4, label=lab)
                out[f"{rname}|limit {f}|{t}"] = y
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([2, 3, 5, 10])
            ax.set_title(f"{label}, {rname}", fontsize=10)
            ax.set_xlabel(r"true $p_T$ [GeV] (bin median)")
            style(ax)
        axes[r, 0].set_ylabel("1σ resolution")
    fig.suptitle(r"$t\bar t$ with 200 pileup, odd-numbered interactions: fits vs the limits", y=0.995, fontsize=12.5, color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.955), fontsize=9.5, labelcolor=INK)
    fig.subplots_adjust(left=0.045, right=0.995, bottom=0.07, top=0.86, wspace=0.25, hspace=0.38)
    fig.savefig(HERE / "ttbar_vs_pt.png", dpi=170)
    plt.close(fig)
    return out, {f"{lo}-{hi}": [int((rm & (tpt >= lo) & (tpt < hi)).sum()) for rm in (teta < 0.9, teta >= 0.9)] for lo, hi in bins}


def numbers():
    regions = {"all": np.ones(len(pt), bool), "barrel": aeta < 0.9, "endcap": aeta >= 0.9} | \
              {f"pT {lo:g}-{hi:g}": (pt >= lo) & (pt < hi) for lo, hi in PT_GROUPS}
    J = dict(counts={k: int(m.sum()) for k, m in regions.items()}, mu={}, slope={})
    for t in T5:
        J["mu"][t] = {m: {k: s68(err[m, t][g]) for k, g in regions.items()} for m in [x[0] for x in METHODS] + ["fastfit_sim"]}
        J["mu"][t] |= {f"limit {f}": {k: lim(floor[f][g, T5.index(t)]) for k, g in regions.items()} for f in FLOORS}
        # how much of FastFit's error the reco net carries: least-squares slope of the net's error on FastFit's (central 98% of both)
        a, b = err["fastfit_reco", t], err["net_reco", t]
        for k in ("all", "barrel", "endcap"):
            g = regions[k] & (np.abs(a) < np.percentile(np.abs(a[regions[k]]), 98)) & (np.abs(b) < np.percentile(np.abs(b[regions[k]]), 98))
            J["slope"].setdefault(t, {})[k] = dict(slope=float(np.polyfit(a[g], b[g], 1)[0]), r=float(np.corrcoef(a[g], b[g])[0, 1]))
    return J, regions


def tables(J):
    (HERE / "tables").mkdir(exist_ok=True)
    cols = list(J["counts"])
    names = dict(fastfit_sim="FastFit, sim hits", fastfit_reco="FastFit, reco hits", net_reco="Deck nets retrained on reco hits",
                 fit_reco="Robust fit + lookup table, reco hits", net_sim="Deck nets, sim hits", **{"limit low": "Limit: lower sensors, stated errors",
                 "limit both": "Limit: both sensors, stated errors", "limit cal": "Limit: both, measured errors", "limit cal+ms": "Limit: both, measured errors + scattering"})
    fmt = dict(d0="{:.0f}", z0="{:.2f}", phi="{:.3f}", pt="{:.2f}", eta="{:.1f}")
    lines = []
    for t in T5:
        sc = UNIT[t][0]
        lines.append(r"\multicolumn{%d}{@{}l}{\emph{%s}}\\" % (len(cols) + 1, UNIT[t][1].replace("µ", r"\textmu ").replace("%", r"\%")))
        for key in ("fastfit_sim", "net_sim", "fastfit_reco", "net_reco", "fit_reco", "limit low", "limit both", "limit cal", "limit cal+ms"):
            lines.append(names[key] + " & " + " & ".join(fmt[t].format(sc * J["mu"][t][key][c]) for c in cols) + r"\\")
        lines.append(r"\addlinespace[3pt]")
    (HERE / "tables" / "mu.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    vs_eta()
    vs_pt()
    J, _ = numbers()
    J["ttbar"], J["ttbar_counts"] = ttbar()
    zb = HERE / "zbox.npz"
    if zb.exists():
        Z = np.load(zb)
        zp, ze = Z["pt"], np.abs(Z["eta"])
        J["zbox"] = {k: dict(n=int(m.sum()), w=s68(Z["w"][m]), box=s68(Z["box"][m]), predicted=lim(Z["sigma_w"][m]))
                     for k, m in (("all", np.ones(len(zp), bool)), ("barrel", ze < 0.9), ("endcap", ze >= 0.9), ("pT 10-30", (zp >= 10) & (zp < 30)),
                                  ("pT >= 30", zp >= 30), ("pT >= 30 barrel", (zp >= 30) & (ze < 0.9)), ("pT >= 30 endcap", (zp >= 30) & (ze >= 0.9)))}
    tables(J)
    (HERE / "limits.json").write_text(json.dumps(J, indent=1))
    for t in T5:
        print(t, {k: round(v["all"], 4) for k, v in J["mu"][t].items()}, "slope", J["slope"][t])
