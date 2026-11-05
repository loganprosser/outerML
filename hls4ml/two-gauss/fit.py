"""Two-Gaussian model of the error histograms on the deck's 'Error distributions' slide (hits-deck/plots/p11c_err.png):
d0 on the displaced test tracks (FastFit; 256x128 net on FastFit + hit offsets) and z0 on the prompt test tracks (FastFit;
128x128 net), float, 3-seed mean prediction, same runs as make_plots.part8. Binned Poisson maximum-likelihood fits of 1 to 4
Gaussians (free means) over the plotted window, then: which tracks populate the narrow and the wide Gaussian (barrel |eta| < 0.9
vs endcap, pT), whether a track wide in d0 is also wide in z0, and whether the net's own per-track sigma absorbs the two widths.
Writes plots/*.png and tables/results.json.

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/two-gauss/fit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hits-deck"))
import make_plots as mp  # noqa: E402  loaders, run selection, pT groups and style of the deck

plt, s68 = mp.plt, mp.s68
BARREL, NBINS = 0.9, 120
STARTS = {1: [(1,)], 2: [(0.5, 2), (0.8, 4), (1, 8), (0.3, 1.5)], 3: [(0.5, 1.5, 5), (0.7, 3, 10), (0.4, 1, 3), (0.3, 2, 8)],
          4: [(0.3, 1, 3, 10), (0.5, 1.5, 5, 15), (0.2, 0.7, 2, 6), (0.4, 1, 2.5, 8)]}
NARROW, WIDE, ONE = "#0072B2", "#D55E00", "0.55"
OUT = {}


def expected(p, edges):
    """p = (log N, mean, log sigma) per Gaussian -> expected tracks per bin"""
    return sum(np.exp(a) * np.diff(ndtr((edges - m) / np.exp(s))) for a, m, s in p.reshape(-1, 3))


def deviance(n, m):
    """Baker-Cousins Poisson chi2 (-2 log likelihood ratio to the saturated model), ~ chi2(bins - parameters); valid at low counts"""
    m = np.maximum(m, 1e-300)
    return float(2 * np.sum(m - n + n * np.log(np.where(n > 0, n, 1) / m)))


def fit(x, edges, k):
    """k Gaussians to the histogram of x, best of several starts; components narrowest first as (fraction, mean, sigma)"""
    n = np.histogram(x, edges)[0]
    mid = (edges[1:] + edges[:-1]) / 2
    best = None
    for widths in STARTS[k]:
        p0 = np.ravel([(np.log(n.sum() / k), mid[np.argmax(n)], np.log(w * s68(x))) for w in widths])
        f = lambda p: deviance(n, expected(p, edges))
        r = minimize(f, minimize(f, p0, method="L-BFGS-B").x, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-7, fatol=1e-7))
        best = r if best is None or r.fun < best.fun else best
    p = best.x.reshape(-1, 3)[np.argsort(best.x.reshape(-1, 3)[:, 2])]
    N = np.exp(p[:, 0])
    ndf = len(n) - 3 * k
    return dict(p=p.ravel(), comps=[(float(f), float(m), float(np.exp(s))) for f, m, s in zip(N / N.sum(), p[:, 1], p[:, 2])],
                dev=best.fun, ndf=ndf, chi2_ndf=best.fun / ndf, pvalue=float(chi2.sf(best.fun, ndf)), n=n)


def model_s68(comps, edges):
    """1σ resolution (half the 15.87-84.13% interval) of the fitted mixture, truncated to the window like the data it is compared with"""
    x = np.linspace(edges[0], edges[-1], 200001)
    cdf = sum(f * ndtr((x - m) / s) for f, m, s in comps)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    return float(np.diff(np.interp([0.1587, 0.8413], cdf, x))[0] / 2)


def p_wide(x, comps):
    """per-track probability of belonging to the wide Gaussian (Bayes with the fitted fractions)"""
    d = [f / s * np.exp(-0.5 * ((x - m) / s) ** 2) for f, m, s in comps]
    return d[1] / (d[0] + d[1] + 1e-300)


def split_test(x, edges, masks):
    """each group of tracks as its own single Gaussian (its own fit); their sum against the histogram of all tracks"""
    n = np.histogram(x, edges)[0]
    m = sum(expected(fit(x[k], edges, 1)["p"], edges) for k in masks)
    d, ndf = deviance(n, m), len(n) - 3 * len(masks)
    return dict(groups=len(masks), dev=d, ndf=ndf, chi2_ndf=d / ndf)


def samples():
    Td, Tp = mp.hs_test("disp"), mp.fc_test("prompt")
    assert np.array_equal(Td["eta"], Tp["eta"]) and np.array_equal(Td["pt"], Tp["pt"])  # same tracks, same order
    D = mp.runs(lambda lr, sd: mp.HS / "runs" / f"disp_ff_local_lr{lr}_seed{sd}")
    Z = mp.runs(lambda lr, sd: mp.FC / "runs" / "128x128" / f"z0_ff_local_cl_lr{lr}_seed{sd}")
    d0, z0 = np.mean([r[1]["disp_pred_um"] for r in D], 0), Tp["ff_z0"] + np.mean([r[1]["prompt_float_pred_um"] for r in Z], 0)
    sd0, sz0 = (np.mean([r[1][k] for r in R], 0) for R, k in ((D, "disp_sigma_um"), (Z, "prompt_float_sigma_um")))
    S = dict(d0_ff=dict(t="d0", who="FastFit", sample="displaced", err=Td["ff"] - Td["true"], lim=600),
             d0_nn=dict(t="d0", who="256×128 net", sample="displaced", err=d0 - Td["true"], lim=600, sigma=sd0),
             z0_ff=dict(t="z0", who="FastFit", sample="prompt", err=Tp["ff_z0"] - Tp["z0"], lim=1500),
             z0_nn=dict(t="z0", who="128×128 net", sample="prompt", err=z0 - Tp["z0"], lim=1500, sigma=sz0))
    return S, Tp["eta"], Tp["pt"]


def check():
    """the fit recovers a known mixture (70% sigma 20 at +5, 30% sigma 120 at -10, 12k tracks) and its chi2/ndf is ~1"""
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(5, 20, 8400), rng.normal(-10, 120, 3600)]
    f = fit(x, np.linspace(-600, 600, NBINS + 1), 2)
    (f1, m1, s1), (f2, m2, s2) = f["comps"]
    assert abs(f1 - 0.7) < 0.03 and abs(s1 - 20) < 1.5 and abs(s2 - 120) < 8 and abs(m1 - 5) < 1.5 and f["chi2_ndf"] < 1.5, f["comps"]


def main():
    check()
    plt.rcParams.update({"font.size": 11})
    (HERE / "plots").mkdir(exist_ok=True)
    (HERE / "tables").mkdir(exist_ok=True)
    S, eta, pt = samples()
    barrel = eta < BARREL
    groups = [(pt >= lo) & (pt < hi) for lo, hi in zip(mp.PT_EDGES[:-1], mp.PT_EDGES[1:])]
    for key, s in S.items():
        e, edges = s["err"], np.linspace(-s["lim"], s["lim"], NBINS + 1)
        inw = np.abs(e) < s["lim"]
        F = {k: fit(e, edges, k) for k in (1, 2, 3, 4)}
        s["edges"], s["F"], s["pw"] = edges, F, p_wide(e, F[2]["comps"])
        s["reg"] = {r: fit(e[m], edges, 2) for r, m in (("barrel", barrel), ("endcap", ~barrel))}
        pw = s["pw"]
        OUT[key] = dict(
            who=s["who"], sample=s["sample"], window_um=s["lim"], outside_window=float(np.mean(~inw)), s68_all=s68(e), s68_window=s68(e[inw]),
            fits={k: dict(comps=f["comps"], chi2_ndf=f["chi2_ndf"], ndf=f["ndf"], pvalue=f["pvalue"], s68_model=model_s68(f["comps"], edges))
                  for k, f in F.items()},
            regions={r: dict(comps=f["comps"], chi2_ndf=f["chi2_ndf"], tracks=int(f["n"].sum())) for r, f in s["reg"].items()},
            barrel_share=dict(all=float(barrel.mean()), narrow=float(np.sum((1 - pw) * barrel) / np.sum(1 - pw)), wide=float(np.sum(pw * barrel) / np.sum(pw))),
            p_wide_by_pt=[dict(lo=lo, hi=hi, barrel=float(pw[g & barrel].mean()), endcap=float(pw[g & ~barrel].mean()))
                          for g, lo, hi in zip(groups, mp.PT_EDGES[:-1], mp.PT_EDGES[1:])],
            split_tests={"barrel/endcap": split_test(e, edges, [barrel, ~barrel]), "5 pT groups": split_test(e, edges, groups),
                         "barrel/endcap x 5 pT groups": split_test(e, edges, [g & b for g in groups for b in (barrel, ~barrel)])})
        if "sigma" in s:  # error / the net's own predicted sigma: one Gaussian if the per-track sigma carries the two widths
            z, zed = e / s["sigma"], np.linspace(-6, 6, NBINS + 1)
            OUT[key]["over_sigma"] = {k: dict(comps=f["comps"], chi2_ndf=f["chi2_ndf"]) for k, f in ((k, fit(z, zed, k)) for k in (1, 2))}
    # is a track wide in d0 also wide in z0? same tracks: d0 on their displaced copy, z0 on the prompt copy
    for who in ("ff", "nn"):
        a, b = S[f"d0_{who}"]["pw"], S[f"z0_{who}"]["pw"]
        within = [float(np.corrcoef(a[g], b[g])[0, 1]) for g in groups]
        OUT[f"d0_z0_{who}"] = dict(corr=float(np.corrcoef(a, b)[0, 1]), corr_within_pt=within,
                                   wide_z0_given_wide_d0=float(np.mean(b[a > 0.5] > 0.5)), wide_z0=float(np.mean(b > 0.5)))
    plot_fits(S)
    plot_regions(S)
    plot_membership(S, eta, pt)
    (HERE / "tables" / "results.json").write_text(json.dumps(OUT, indent=1, default=float))
    for key, o in OUT.items():
        print(key, json.dumps(o, default=lambda v: round(float(v), 4))[:1500], "\n")


def gauss_curve(ax, comps, edges, color, ls, label=None, lw=1.6, scale=1):
    """sum of Gaussians drawn as expected tracks per bin"""
    x, w = np.linspace(edges[0], edges[-1], 2000), edges[1] - edges[0]
    N = scale * w / np.sqrt(2 * np.pi)
    ax.plot(x, sum(N * f / s * np.exp(-0.5 * ((x - m) / s) ** 2) for f, m, s in comps), color=color, ls=ls, lw=lw, label=label)


def fmt_comp(f, m, s):
    return f"{100 * f:.0f}%, σ = {s:.0f} µm, mean {m:+.0f} µm"


def plot_fits(S):
    fig = plt.figure(figsize=(13, 9.2), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=(3, 1, 3, 1))
    for i, (key, s) in enumerate(S.items()):
        r, c = 2 * (i // 2), i % 2
        a, ar = fig.add_subplot(gs[r, c]), fig.add_subplot(gs[r + 1, c])
        F, edges = s["F"], s["edges"]
        n, mid, tot = F[2]["n"], (edges[1:] + edges[:-1]) / 2, F[2]["n"].sum()
        k = n > 0
        a.errorbar(mid[k], n[k], yerr=np.sqrt(n[k]), fmt="o", ms=2.5, color="k", lw=0.8, label="tracks")
        gauss_curve(a, F[1]["comps"], edges, ONE, ":", f"1 Gaussian: χ²/ndf = {F[1]['chi2_ndf']:.0f}", scale=tot)
        gauss_curve(a, F[2]["comps"], edges, "0.15", "-", f"2 Gaussians: χ²/ndf = {F[2]['chi2_ndf']:.1f}", scale=tot)
        for comp, col, name in zip(F[2]["comps"], (NARROW, WIDE), ("narrow", "wide")):
            gauss_curve(a, [comp], edges, col, "--", f"{name}: {fmt_comp(*comp)}", lw=1.3, scale=tot)
        a.set(yscale="log", xlim=(edges[0], edges[-1]), ylim=(0.5, 30 * n.max()), ylabel="tracks per bin")
        a.set_title(f"${s['t'][0]}_0$ error, {s['who']}, {s['sample']} test tracks  (χ²/ndf with 3 Gaussians {F[3]['chi2_ndf']:.1f}, with 4 {F[4]['chi2_ndf']:.1f})", fontsize=11.5)
        a.legend(frameon=False, fontsize=9, loc="upper left")
        a.tick_params(labelbottom=False)
        mp.style(a)
        m = expected(F[2]["p"], edges)
        ar.bar(mid, (n - m) / np.sqrt(np.maximum(m, 1)), width=edges[1] - edges[0], color="0.4")
        ar.axhline(0, color="k", lw=0.6)
        ar.set(xlim=a.get_xlim(), ylim=(-6, 6), ylabel="(data − fit)\n/ √fit", xlabel=rf"${s['t'][0]}_0$ predicted − true [$\mu$m]")
        mp.style(ar)
    fig.savefig(HERE / "plots" / "fits.png", dpi=200)
    plt.close(fig)


def plot_regions(S):
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.6), layout="constrained")
    for a, (key, s) in zip(ax.ravel(), S.items()):
        edges = s["edges"]
        mid = (edges[1:] + edges[:-1]) / 2
        for r, col, ls, name in (("barrel", "#009E73", "-", f"barrel |η| < {BARREL}"), ("endcap", "#CC79A7", "--", f"|η| ≥ {BARREL}")):
            f = s["reg"][r]
            a.step(mid, np.maximum(f["n"], 0.1), where="mid", color=col, lw=1.2, alpha=0.6)
            lab = f"{name}, {f['n'].sum():,} tracks:\n  " + "\n  ".join(fmt_comp(*c) for c in f["comps"])
            gauss_curve(a, f["comps"], edges, col, ls, lab, lw=1.8, scale=f["n"].sum())
        a.set(yscale="log", xlim=(edges[0], edges[-1]), ylim=(0.5, 60 * s["reg"]["barrel"]["n"].max()), ylabel="tracks per bin",
              xlabel=rf"${s['t'][0]}_0$ predicted − true [$\mu$m]")
        a.set_title(f"${s['t'][0]}_0$ error, {s['who']}, each region fitted with 2 Gaussians", fontsize=11.5)
        a.legend(frameon=False, fontsize=8.6, loc="upper left")
        mp.style(a)
    fig.savefig(HERE / "plots" / "regions.png", dpi=200)
    plt.close(fig)


def plot_membership(S, eta, pt):
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), layout="constrained", sharey=True)
    edges = np.round(np.arange(0, 2.61, 0.2), 2)
    for a, (key, s) in zip(ax, S.items()):
        for g, (lo, hi) in enumerate(zip(mp.PT_EDGES[:-1], mp.PT_EDGES[1:])):
            x, y = [], []
            for elo, ehi in zip(edges[:-1], edges[1:]):
                m = (pt >= lo) & (pt < hi) & (eta >= elo) & (eta < ehi)
                if m.sum() >= mp.MIN_TRACKS:
                    x.append((elo + ehi) / 2)
                    y.append(s["pw"][m].mean())
            lab = rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T$ {lo:g}–{hi:g} GeV"
            a.plot(x, y, mp.MARKERS[g] + "-", color=mp.COLORS[g], ms=5, lw=1.6, label=lab)
        a.axvline(BARREL, color="0.4", ls="--", lw=0.8)
        a.set(xlabel=r"true $|\eta|$", ylim=(0, 1), xlim=(0, 2.6))
        a.set_title(f"${s['t'][0]}_0$, {s['who']}", fontsize=11.5)
        mp.style(a, "both")
    ax[0].set_ylabel("mean probability of\nthe wide Gaussian")
    ax[0].text(BARREL + 0.04, 0.96, "|η| = 0.9", fontsize=9, color="0.35", va="top")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=5, fontsize=10, loc="outside upper center")
    fig.savefig(HERE / "plots" / "membership.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
