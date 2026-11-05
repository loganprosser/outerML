"""The two Gaussians of fit.py as functions of the track's FastFit pT and |eta| (the values the trigger has), per track:
  error ~ (1 - w) N(mu, s_n) + w N(mu, s_w)
  s_n^2 = a_n^2 + (b_n cosh^k_n(eta) / pT)^2,   s_w^2 = s_n^2 + a_w^2 + (b_w cosh^k_w(eta) / pT)^2,   w = logistic(c0 + c1 ln(pT / 30 GeV) + c2 (|eta| - 1))
fitted by unbinned maximum likelihood, truncated to the window of fit.py. Checked against a kernel (local-likelihood) estimate: at each
(pT, |eta|) point the same two Gaussians with constant parameters, tracks weighted by a Gaussian kernel in (ln pT, |eta|).
Then: does the function reproduce the histograms and the per-bin widths, and does it tell which Gaussian a track is in?
Writes plots/kernel_*.png and tables/kernel.json.

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/two-gauss/kernel.py
"""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from sklearn.metrics import roc_auc_score

import fit as F  # samples, deviance, window and style of the two-Gaussian study

mp, plt, s68, HERE = F.mp, F.plt, F.s68, F.HERE
NAMES = ("mu", "a_n", "b_n", "k_n", "a_w", "b_w", "k_w", "c0", "c1", "c2")
SLICES = (8, 20, 45, 110)  # GeV, pT values at which the kernel estimate is drawn
H_LNPT, H_ETA, MIN_NEFF = 0.3, 0.1, 300
OUT = {}


def nll(mu, sn, sw, w, x, L, wt=1.0):
    """two-Gaussian negative log likelihood truncated to |x| < L; sn, sw, w scalars or per-track arrays; wt per-track weights"""
    z = lambda s: ndtr((L - mu) / s) - ndtr((-L - mu) / s)
    d = (1 - w) / sn * np.exp(-0.5 * ((x - mu) / sn) ** 2) + w / sw * np.exp(-0.5 * ((x - mu) / sw) ** 2)
    return -float(np.sum(wt * (np.log(d + 1e-300) - np.log((1 - w) * z(sn) + w * z(sw)))))


def widths(p, pt, eta):
    """p (see NAMES; a, b as logs, in um and um GeV) -> per-track (mu, s_n, s_w, w)"""
    mu, an, bn, kn, aw, bw, kw, c0, c1, c2 = p
    ch = np.cosh(eta)
    sn2 = np.exp(2 * an) + (np.exp(bn) * ch ** kn / pt) ** 2
    sw2 = sn2 + np.exp(2 * aw) + (np.exp(bw) * ch ** kw / pt) ** 2
    return mu, np.sqrt(sn2), np.sqrt(sw2), expit(c0 + c1 * np.log(pt / 30) + c2 * (eta - 1))


def fit_function(x, pt, eta, L):
    f = lambda p: nll(*widths(p, pt, eta), x, L)
    best = None
    q = np.log(F.s68(x) / 50)  # error scale vs the truth-hit d0 (51 um): reco z0 is ~100x wider
    starts = [(0, np.log(300), np.log(3000), -1.5), (0, np.log(1000), np.log(10000), -1), (0, np.log(100), np.log(1000), -2.5)]
    starts += [(q, np.log(300) + q, np.log(3000) + q, -1.5)] if abs(q) > np.log(3) else []
    for qa, bn, bw, c0 in starts:
        p0 = np.array([np.median(x), np.log(10) + qa, bn, 1, np.log(30) + qa, bw, 1, c0, 0, 0])
        r = minimize(f, p0, method="L-BFGS-B")
        r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-6))
        best = r if best is None or r.fun < best.fun else best
    return best.x, best.fun


def fit_local(x, wt, L, mu, scale):
    """two Gaussians at one (pT, |eta|) point, kernel-weighted tracks, mean fixed to the function's -> (s_n, s_w, w) at that pT.
    Widths scale per track as 1/pT inside the kernel (scale = pT_point / pT_track; the function's constant terms are ~0), so the
    kernel's own pT spread does not pose as a tail. A wide sigma beyond ~3x the window is not measurable from the window: capped."""
    q = np.sqrt(np.sum(wt * ((x - mu) / scale) ** 2) / wt.sum())
    f = lambda p: nll(mu, np.exp(p[0]) * scale, np.sqrt(np.exp(2 * p[0]) + np.exp(2 * p[1])) * scale, expit(p[2]), x, L, wt)
    bounds = [(None, None), (None, np.log(3 * L)), (-6, 0)]
    r = min((minimize(f, [np.log(s * q), min(np.log(4 * q), np.log(2 * L)), c], method="Nelder-Mead", bounds=bounds,
                      options=dict(maxiter=4000, xatol=1e-5, fatol=1e-6)) for s, c in ((0.3, -1), (0.6, -2.5))), key=lambda r: r.fun)
    return float(np.exp(r.x[0])), float(np.sqrt(np.exp(2 * r.x[0]) + np.exp(2 * r.x[1]))), float(expit(r.x[2]))


def model_hist(p, pt, eta, edges, L):
    """expected tracks per bin: each in-window track's truncated two-Gaussian bin probabilities, summed"""
    mu, sn, sw, w = widths(p, pt, eta)
    cdf = lambda s: ndtr((edges[None, :] - mu) / s[:, None])
    z = lambda s: ndtr((L - mu) / s) - ndtr((-L - mu) / s)
    return np.sum(((1 - w)[:, None] * np.diff(cdf(sn), axis=1) + w[:, None] * np.diff(cdf(sw), axis=1))
                  / ((1 - w) * z(sn) + w * z(sw))[:, None], axis=0)


def model_s68(p, pt, eta, L):
    """1σ resolution (half the 15.87-84.13% interval) the function predicts for a set of tracks, untruncated"""
    mu, sn, sw, w = widths(p, pt, eta)
    x, cdf = np.linspace(-6 * L, 6 * L, 12001), 0
    for a, b, wi in zip(sn, sw, w):
        cdf = cdf + (1 - wi) * ndtr((x - mu) / a) + wi * ndtr((x - mu) / b)
    return float(np.diff(np.interp([0.1587, 0.8413], cdf / len(sn), x))[0] / 2)


def posterior(p, x, pt, eta):
    mu, sn, sw, w = widths(p, pt, eta)
    dn, dw = (1 - w) / sn * np.exp(-0.5 * ((x - mu) / sn) ** 2), w / sw * np.exp(-0.5 * ((x - mu) / sw) ** 2)
    return dw / (dn + dw + 1e-300)


def soft_auc(score, p):
    """AUC of score for the latent membership, each track counted as wide with weight p and narrow with weight 1 - p"""
    return float(roc_auc_score(np.r_[np.ones_like(p), np.zeros_like(p)], np.r_[score, score], sample_weight=np.r_[p, 1 - p]))


def check(pt, eta):
    """the fit recovers a known function on the real pT, |eta| of the test tracks (5 copies, so the sparse high-pT tail is measured to ~3%)"""
    rng, pt, eta = np.random.default_rng(1), np.tile(pt, 5), np.tile(eta, 5)
    p = np.array([0, np.log(12), np.log(400), 1.0, np.log(40), np.log(3000), 1.5, -1.8, -0.4, 0.5])
    mu, sn, sw, w = widths(p, pt, eta)
    x = np.where(rng.random(len(pt)) < w, rng.normal(0, sw), rng.normal(0, sn))
    k = np.abs(x) < 600
    q, _ = fit_function(x[k], pt[k], eta[k], 600)
    for pi, ei in ((5, 0.3), (20, 1.5), (80, 0.5)):
        a, b = (np.array([np.ravel(t)[0] for t in widths(v, np.array([pi]), np.array([ei]))])[1:] for v in (p, q))
        assert np.all(np.abs(b[:2] / a[:2] - 1) < 0.08) and abs(b[2] - a[2]) < 0.05, (pi, ei, a, b)


def main():
    plt.rcParams.update({"font.size": 11})
    S, _, _ = F.samples()
    T = mp.fc_test("prompt")
    pt, eta = T["pt"] * np.abs(T["c_t"] / T["X"][:, 0]), np.abs(T["X"][:, 1])  # FastFit pT (pT ~ 1/|c|) and |eta|
    check(pt, eta)
    R = json.loads((HERE / "tables" / "results.json").read_text())
    groups = [(pt >= lo) & (pt < hi) for lo, hi in zip(mp.PT_EDGES[:-1], mp.PT_EDGES[1:])]
    eta_grid = np.round(np.arange(0.1, 2.41, 0.2), 2)
    for key, s in S.items():
        L, e = s["lim"], s["err"]
        s["edges"] = np.linspace(-L, L, F.NBINS + 1)
        k = np.abs(e) < L
        x, pk, ek = e[k], pt[k], eta[k]
        p, f = fit_function(x, pk, ek, L)
        const = minimize(lambda q: nll(q[0], np.exp(q[1]), np.sqrt(np.exp(2 * q[1]) + np.exp(2 * q[2])), expit(q[3]), x, L),
                         [np.median(x), np.log(20), np.log(200), -0.5], method="Nelder-Mead", options=dict(maxiter=8000, fatol=1e-6)).fun
        n = np.histogram(x, s["edges"])[0]
        m = model_hist(p, pk, ek, s["edges"], L)
        post, prior = posterior(p, x, pk, ek), widths(p, pk, ek)[3]
        o = OUT[key] = dict(params=dict(zip(NAMES, map(float, p))), tracks=int(k.sum()),
                            readable=dict(mu_um=float(p[0]), a_n_um=float(np.exp(p[1])), b_n_um_gev=float(np.exp(p[2])), k_n=float(p[3]),
                                          a_w_um=float(np.exp(p[4])), b_w_um_gev=float(np.exp(p[5])), k_w=float(p[6]), c=list(map(float, p[7:]))),
                            nll_per_track=dict(function=f / k.sum(), constant=const / k.sum()),
                            hist_chi2_ndf=F.deviance(n, m) / (len(n) - len(p)), hist_chi2_ndf_ref={n_: R[key]["fits"][n_]["chi2_ndf"] for n_ in "24"},
                            prior_w=dict(p5=float(np.percentile(prior, 5)), median=float(np.median(prior)), p95=float(np.percentile(prior, 95))),
                            mean_posterior=float(post.mean()), auc_prior=soft_auc(prior, post), auc_sigma_n=soft_auc(widths(p, pk, ek)[1], post))
        if "sigma" in s:  # same model with the net's own sigma in place of the function of pT and |eta|: do the hits know more?
            sg = np.minimum(s["sigma"][k], 100 * L)  # 4-5 tracks overflow the float sigma head (up to 1e38 um): cap as uninformative
            g = lambda q: nll(q[0], np.exp(q[1]) * sg, np.sqrt(np.exp(2 * q[1]) + np.exp(2 * q[2])) * sg, expit(q[3] + q[4] * np.log(sg / np.median(sg))), x, L)
            r = minimize(g, [0, np.log(0.8), np.log(1.5), -2, 0], method="Nelder-Mead", options=dict(maxiter=8000, fatol=1e-6))
            o["nll_per_track"]["net_sigma"] = r.fun / k.sum()
            o["auc_net_sigma"] = soft_auc(sg, post)
        # per-bin 1σ resolution: data (all tracks, as in the deck) vs what the function predicts for the same tracks
        o["by_bin"] = []
        for gi, gm in enumerate(groups):
            for elo, ehi in zip(mp.ETA_EDGES[:-1], mp.ETA_EDGES[1:]):
                b = gm & (eta >= elo) & (eta < ehi)
                if b.sum() >= mp.MIN_TRACKS:
                    o["by_bin"].append(dict(group=gi, eta=(elo + ehi) / 2, n=int(b.sum()), data=s68(e[b]), function=model_s68(p, pt[b], eta[b], L)))
        # kernel estimate at the drawn pT slices
        o["kernel"] = []
        for ps in SLICES:
            for eg in eta_grid:
                wt = np.exp(-0.5 * ((np.log(pk / ps) / H_LNPT) ** 2 + ((ek - eg) / H_ETA) ** 2))
                neff = wt.sum() ** 2 / np.sum(wt ** 2)
                if neff >= MIN_NEFF:
                    sn, sw, w = fit_local(x, wt / wt.mean(), L, p[0], ps / pk)
                    o["kernel"].append(dict(pt=ps, eta=float(eg), neff=float(neff), s_n=sn, s_w=sw, w=w))
        s["p"] = p
        print(key, json.dumps({q: v for q, v in o.items() if q not in ("by_bin", "kernel")}, default=lambda v: round(float(v), 4)), "\n", flush=True)
    (HERE / "tables" / "kernel.json").write_text(json.dumps(OUT, indent=1, default=float))
    plot_kernel(S)
    plot_bins(S)


def plot_kernel(S):
    fig, ax = plt.subplots(4, 3, figsize=(13, 13), layout="constrained", sharex=True)
    e = np.linspace(0, 2.5, 200)
    for row, (key, s) in zip(ax, S.items()):
        K = OUT[key]["kernel"]
        for j, ps in enumerate(SLICES):
            kk = [r for r in K if r["pt"] == ps]
            f = widths(s["p"], np.full_like(e, ps), e)
            for a, q, fv in zip(row, ("s_n", "s_w", "w"), f[1:]):
                a.plot([r["eta"] for r in kk], [r[q] for r in kk], mp.MARKERS[j], color=mp.COLORS[j], ms=5, label=f"kernel, $p_T$ ≈ {ps} GeV")
                a.plot(e, fv, "-", color=mp.COLORS[j], lw=1.5, label=f"function, $p_T$ = {ps} GeV")
        for a, q in zip(row, ("narrow Gaussian σ [µm]", "wide Gaussian σ [µm]", "wide fraction")):
            a.set_ylabel(q)
            if "σ" in q:
                a.set_yscale("log")
            else:
                a.set_ylim(0, 0.6)
            a.axvline(F.BARREL, color="0.5", ls="--", lw=0.7)
            mp.style(a, "both")
        row[0].set_title(f"${s['t'][0]}_0$, {s['who']}", loc="left", fontsize=12)
    for a in ax[-1]:
        a.set_xlabel(r"FastFit $|\eta|$")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=4, fontsize=9.5, loc="outside upper center")
    fig.savefig(HERE / "plots" / "kernel_function.png", dpi=180)
    plt.close(fig)


def plot_bins(S):
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained")
    for a, (key, s) in zip(ax, S.items()):
        B = OUT[key]["by_bin"]
        for g, (lo, hi) in enumerate(zip(mp.PT_EDGES[:-1], mp.PT_EDGES[1:])):
            b = [r for r in B if r["group"] == g]
            lab = rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T$ {lo:g}–{hi:g} GeV"
            a.plot([r["eta"] for r in b], [r["data"] for r in b], mp.MARKERS[g], color=mp.COLORS[g], ms=5, label=f"{lab}, data")
            a.plot([r["eta"] for r in b], [r["function"] for r in b], "-", color=mp.COLORS[g], lw=1.5, label=f"{lab}, function")
        a.set(yscale="log", xlabel=r"FastFit $|\eta|$", xlim=(0, 2.6))
        a.set_title(f"${s['t'][0]}_0$, {s['who']}", fontsize=12)
        mp.style(a, "both")
    ax[0].set_ylabel("1σ resolution [µm]")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h[::2] + h[1:2], [l.replace(", data", "") for l in lab[::2]] + ["line: function"], frameon=False, ncol=6, fontsize=9.5,
               loc="outside upper center")
    fig.savefig(HERE / "plots" / "kernel_bins.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
