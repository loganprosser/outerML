"""pipeline.tex, 'Where a network can go': three figures, 1 sigma against the true pT, all |eta| (cluster: needs matplotlib)
  plots/nets_reco.pdf   reco hits, the first paper's 12,126 test tracks: plain fit, NN1, NN2, NN3, all three (16x16, one net = mean over its 5 seeds, results_seeds.json),
                        official Kalman filter model O5 (kf-reco/kf_reco.json, same tracks)
  plots/nets_stubs.pdf  official L1 stubs (stubs/results_nets_g17.json): the gigafitter variants only: Lorentz shift, + LUT, + NN3, + NN2, + all three
                        (one net = mean over 5 seeds, band = lowest to highest seed)
  plots/nets_kf.pdf     official L1 stubs: gigafitter + LUT, gigafitter + all three, official and firmware Kalman filters, best possible (Cramer-Rao, L4m)
d0 from the 5-parameter fit, the other four from the 4-parameter fit with the beam line (stubs) / prompt tracks for z0 (reco hits), as in the papers."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = Path(__file__).resolve().parent
PARS = ("pt", "d0", "z0", "phi", "eta")
TITLE = dict(pt=r"1$\sigma$ $p_T$ [% of $p_T$]", d0=r"1$\sigma$ $d_0$ [$\mu$m]", z0=r"1$\sigma$ $z_0$ [mm]", phi=r"1$\sigma$ $\phi$ [mrad]", eta=r"1$\sigma$ $\eta$ [$10^{-4}$]")
MODE = dict(pt="beam", d0="free", z0="beam", phi="beam", eta="beam")


def panels(series, labels, fname, title):
    """series: list of (label, color, style, f(par) -> list of 1 sigma per bin, band(par) -> (lo, hi) or None)"""
    fig, axs = plt.subplots(2, 3, figsize=(6.4, 4.5))
    axs = axs.ravel()
    axs[5].axis("off")
    x = np.arange(len(labels))
    for ax, p in zip(axs, PARS):
        for lab, col, st, f, band in series:
            y = np.array(f(p), float)
            if not np.isfinite(y).any():
                continue
            if band is not None:
                lo, hi = band(p)
                ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(x, y, st, color=col, ms=3, lw=1.6 if "--" in st else 1.1, label=lab)
        if p in ("d0", "phi"):
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(x, labels, fontsize=6, rotation=45)
        ax.set_title(TITLE[p], fontsize=8)
        ax.set_xlabel(r"true $p_T$ [GeV]", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, which="both")
    h, lab = [], []
    for ax in axs[:5]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    axs[5].legend(h, lab, loc="center", frameon=False, fontsize=6.5)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "plots" / fname)
    fig.savefig(HERE / "plots" / fname.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)


def reco():
    S = json.load(open(HERE / "results_seeds.json"))
    K = json.load(open(HERE / "kf-reco" / "kf_reco.json"))
    bins = S["bins"]
    assert bins == K["bins"], (bins, K["bins"])
    G = S["groups"]

    def one_net(c):
        g = G[f"{c}|16x16|0.003"]
        return lambda p: [np.mean([g["per_seed"][str(s)]["s68"][f"{p}|all|{b}"] for s in g["seeds"]]) for b in bins]

    plain = lambda p: [S["plain"]["s68"][f"{p}|all|{b}"] for b in bins]
    o5 = lambda p: [K["rows"]["O5"]["s68"][f"{p}|all|{b}"] for b in bins]
    # consistency: kf-reco's plain fit is the same fit on the same tracks
    d = max(abs(K["refs"]["plain"]["s68"][f"{p}|all|{b}"] / S["plain"]["s68"][f"{p}|all|{b}"] - 1) for p in PARS for b in bins)
    print("reco plain: kf-reco vs results_seeds max rel diff", d)
    series = [("plain fit (no network)", "0.55", "o-", plain, None), ("NN1 on the hits", "#66a61e", "v-", one_net("1"), None),
              ("NN2 between FastFit and the Gauss-Newton steps", "#d95f02", "s-", one_net("2"), None), ("NN3 after the fit", "#1b9e77", "^-", one_net("3"), None),
              ("all three", "#e7298a", "D-", one_net("123"), None), ("official Kalman filter model (kf-reco O5)", "k", "x--", o5, None)]
    panels(series, ["0-30", "30-65", "65-100", "100-135", "135+"], "nets_reco.pdf", "Reco hits, 12,126 test tracks: where the network sits")
    return {lab: {p: f(p) for p in PARS} for lab, _, _, f, _ in series} | {"plain_check": d}


def stubs():
    R = json.load(open(HERE / "stubs" / "results_nets_g17.json"))
    bins = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
    lab7 = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", "135+"]
    row = lambda key: (lambda p: [R[MODE[p]]["sigma"].get(key, {}).get(f"{p}|all|{b}", np.nan) for b in bins])
    band = lambda key: (lambda p: (row(key + " min")(p), row(key + " max")(p)))
    NN = lambda c: f"{c} 16x16, one net (mean over seeds)"
    gf = [("gigafitter, no correction", "0.55", "o-", row("gigafit + Lorentz"), None), ("gigafitter + LUT (bias table)", "#7570b3", "^-", row("gigafit + Lorentz + LUT"), None),
          ("gigafitter + NN1 on the hits", "#66a61e", "v-", row(NN("NN1")), band(NN("NN1"))),
          ("gigafitter + NN3 after the fit", "#1b9e77", "v-", row(NN("NN3")), band(NN("NN3"))), ("gigafitter + NN2 between the fits", "#d95f02", "s-", row(NN("NN2")), band(NN("NN2"))),
          ("gigafitter + all three networks", "#e7298a", "D-", row(NN("NN123")), band(NN("NN123")))]
    panels(gf, lab7, "nets_stubs.pdf", "Official L1 stubs, 39,447 muons ($d_0$: 39,616): the gigafitter variants (all with the Lorentz shift)")
    kf = [gf[1], gf[5], ("official Kalman filter (CMSSW default)", "k", "o-", row("official KF"), None),
          ("firmware Kalman filter (no $d_0$)", "0.6", "x-", row("firmware KF"), None), ("best possible (Cramér-Rao)", "k", "--", row("Cramer-Rao limit (L4m)"), None)]
    panels(kf, lab7, "nets_kf.pdf", "Official L1 stubs: gigafitter variants against the CMS Kalman filters")
    return {lab: {p: f(p) for p in PARS} for lab, _, _, f, _ in gf + kf[2:]}


if __name__ == "__main__":
    out = dict(reco=reco(), stubs=stubs())
    (HERE / "nets_plots.json").write_text(json.dumps(out, indent=1, default=float))
    print("done")
