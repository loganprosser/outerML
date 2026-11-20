"""Figures for 'reco final - fall26.pptx', the best model against pT: the best fit (both sensors, drop the worst hit, best cluster,
cluster-width errors) + one 16x16 net per parameter on the fit's outputs (reco/reco-nn/test_errors.npz '16x16|fit|{t}|fixed': fixed
point, mean prediction of 3 trained copies), on the 12,126 muon test tracks (z0 prompt, the rest displaced), in the deck's 5 true-pT
groups. Compared with the weighted fit + its net (plots/numbers.json overlay wn_reco), the best fit + its lookup table alone
(test_errors 'fit_lut') and the Cramer-Rao limit with the best fit's hits (reco/reco-hitmodel/crlb_summary.json cls+fpga ms; its
1 sigma is that of Gaussian draws with each track's limit sigma, so it compares with the measured 1 sigma directly).
  plots/best_pt.png    1 sigma vs pT, best model shaded +-1 bootstrap sd
  plots/best_dist.png  error distributions of the best model in 3 pT groups (|eta| < 2.4), with the limit's prediction: the mean of
                       each track's own Gaussian (per-track limit, reco-hitmodel/fits_hm/crlb_cls+fpga_test_disp.npz)

Run from outerML (numpy + matplotlib):  python hls4ml/reco-final/bestpt.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RECO = HERE.parent / "reco"
T5 = ("d0", "z0", "phi", "pt", "eta")
LABEL = dict(d0="d0 [µm]", z0="z0 [mm]", phi="φ [mrad]", pt="pT [% of pT]", eta="η [10⁻⁴]")
UM = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)  # test_errors and the limit have z0 in µm (the numbers.json overlay is in mm)
EDGES = (0, 30, 65, 100, 135, np.inf)  # make_plots.py PT_EDGES
GROUPS = ["0-30", "30-65", "65-100", "100-135", "135-inf"]
TICKS = ["0–30", "30–65", "65–100", "100–135", "≥135"]
GREEN, ORANGE = "#009E73", "#D55E00"  # as sizescan.py
E = np.load(RECO / "reco-nn" / "test_errors.npz")
CR = json.loads((RECO / "reco-hitmodel" / "crlb_summary.json").read_text())["cls+fpga"]["ms"]
WN = json.loads((HERE / "plots" / "numbers.json").read_text())["overlay"]
s68 = lambda e: (np.percentile(e, 84.13) - np.percentile(e, 15.87)) / 2
best = lambda t: UM[t] * E[f"16x16|fit|{t}|fixed"].astype(float)
alone = lambda t: UM[t] * E[f"fit_lut|{t}"].astype(float)
pt = lambda t: E[f"truth_test_{'prompt' if t == 'z0' else 'disp'}|pt"]
grp = lambda t, k: (pt(t) >= EDGES[k]) & (pt(t) < EDGES[k + 1])
lim = lambda t, k: UM[t] * CR[t][f"pT {GROUPS[k]}"]
# per-track limit sigma (column 1: with scattering; test_disp rows, also used for z0, as reco/reco-tails); beyond |eta| 2.4 it collapses
SIG = np.load(RECO / "reco-hitmodel" / "fits_hm" / "crlb_cls+fpga_test_disp.npz")["out"][:, 1]
OK = np.abs(E["truth_test_disp|eta"]) < 2.4


def boot(e, n=300, seed=7):
    rng = np.random.default_rng(seed)
    return np.std([s68(e[rng.integers(0, len(e), len(e))]) for _ in range(n)])


def main():
    plt.rcParams.update({"font.size": 12})
    out = {}
    fig, axs = plt.subplots(1, 5, figsize=(15, 4.6), layout="constrained")
    x = np.arange(5)
    for j, t in enumerate(T5):
        b = [s68(best(t)[grp(t, k)]) for k in range(5)]
        bs = [boot(best(t)[grp(t, k)]) for k in range(5)]
        a = [s68(alone(t)[grp(t, k)]) for k in range(5)]
        lm = [lim(t, k) for k in range(5)]
        wn = list(WN[t]["wn_reco"]["pt"])
        out[t] = dict(best=b, best_boot=bs, fit_lut=a, limit=lm, wnet=wn, ratio=[p / q for p, q in zip(b, lm)])
        ax = axs[j]
        ax.plot(x, wn, "o-", color=GREEN, lw=2, ms=4, label="weighted fit + net")
        ax.plot(x, a, "o:", color=ORANGE, lw=1.8, ms=4, label="best fit alone")
        ax.fill_between(x, np.array(b) - bs, np.array(b) + bs, color=ORANGE, alpha=0.2, lw=0)
        ax.plot(x, b, "o-", color=ORANGE, lw=2.2, ms=5, label="best fit + net (best model)")
        ax.plot(x, lm, "--", color="black", lw=1.6, label="limit (Cramér-Rao)")
        ax.set(ylim=(0, 1.08 * max(wn + a + b + lm)), title=LABEL[t], xticks=x, xlabel="true pT [GeV]")
        ax.set_xticklabels(TICKS, fontsize=9.5, rotation=30)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, which="major", ls=":", color="0.75")
        ax.set_axisbelow(True)
    axs[0].set_ylabel("1σ resolution")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=4, fontsize=11, loc="outside upper center")
    fig.savefig(HERE / "plots" / "best_pt.png", dpi=240)

    rows = (0, 2, 4)
    fig, axs = plt.subplots(3, 5, figsize=(15, 7.2), layout="constrained")
    rng = np.random.default_rng(0)
    for i, k in enumerate(rows):
        for j, t in enumerate(T5):
            ax = axs[i, j]
            m = grp(t, k) & OK
            e, sig = best(t)[m], UM[t] * SIG[m, T5.index(t)]  # error and each track's own limit sigma
            s = s68((rng.normal(size=(20, len(sig))) * sig).ravel())  # the limit's 1 sigma for these tracks
            xs = np.linspace(-4 * s, 4 * s, 241)
            ins = np.abs(e) <= xs[-1]
            ax.hist(e[ins], bins=60, range=(xs[0], xs[-1]), weights=np.full(ins.sum(), 1 / (len(e) * (xs[1] - xs[0]) * 240 / 60)),
                    color=ORANGE, alpha=0.45, histtype="stepfilled", edgecolor=ORANGE, lw=1.2)
            mix = np.mean(np.exp(-0.5 * (xs[:, None] / sig[None, :]) ** 2) / (sig[None, :] * np.sqrt(2 * np.pi)), 1)
            ax.plot(xs, mix, "--", color="black", lw=1.4)
            fmt = (lambda v: f"{v:.3g}")
            far = float(np.mean(np.abs(e) > 4 * sig))
            out[t].setdefault("beyond4_own", {})[GROUPS[k]] = far
            ax.text(0.02, 0.97, f"1σ {fmt(s68(e))} (limit {fmt(s)})\nbeyond 4× own limit: {100 * far:.1f}%", transform=ax.transAxes,
                    va="top", fontsize=11.5, color="0.15")
            ax.set_ylim(0, 1.5 * ax.get_ylim()[1])
            ax.set_yticks([])
            ax.spines[["top", "right", "left"]].set_visible(False)
            if i == 0:
                ax.set_title(LABEL[t])
            if j == 0:
                ax.set_ylabel(f"pT {TICKS[k]} GeV", fontsize=12)
    h = [plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.45), plt.Line2D([], [], color="black", ls="--")]
    fig.legend(h, ["best model: error (estimate − truth), |η| < 2.4", "the limit's prediction: each track's own Gaussian"],
               frameon=False, ncol=2, fontsize=11, loc="outside upper center")
    fig.savefig(HERE / "plots" / "best_dist.png", dpi=240)
    (HERE / "plots" / "best_pt.json").write_text(json.dumps(out, indent=1))
    for t in T5:
        print(t, "best", [round(v, 4) for v in out[t]["best"]], "ratio", [round(v, 3) for v in out[t]["ratio"]])


if __name__ == "__main__":
    main()
