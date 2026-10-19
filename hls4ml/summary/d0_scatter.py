"""Is the d0 net just predicting zero? Scatter / profile / histogram of predicted vs true impact parameters.

Model: seed-42 nll_direct_8x8_ff_only_split_c-eta-phi-d0-z0 (one 8x8 net per parameter, 5 FastFit inputs), fixed point,
12,126 held-out tracks of small-NN/data/filtered_particles_noEta.csv. Writes plots/d0_scatter.{pdf,png} and
tables/d0_scatter.tex (numbers quoted in summary.tex).

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/summary/d0_scatter.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "small-NN" / "eta-vs-param"))
from plot_small_nn_vs_eta import predictions  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BANDS = (("all", 0, 9), ("barrel $|\\eta|<0.9$", 0, 0.9), ("endcap $|\\eta|>2.2$", 2.2, 9))


def stats(pred, true):
    """r, slope of pred on truth (1 = unbiased, 0 = predicts a constant), SD ratio, variance explained."""
    slope = np.cov(pred, true)[0, 1] / np.var(true, ddof=1)
    return dict(r=np.corrcoef(pred, true)[0, 1], slope=slope, sd_ratio=np.std(pred) / np.std(true),
                r2=1 - np.mean((pred - true) ** 2) / np.var(true), sign=np.mean(np.sign(pred) == np.sign(true)))


def pred_vs_true(P):
    """Predicted vs true for every track parameter (global frame), FastFit row and NN row, r and slope in each panel."""
    raw = P["truth_raw"]
    true = dict(pt=P["pt"], phi=raw[:, 2], eta=raw[:, 1], d0=1e4 * raw[:, 3], z0=raw[:, 4])

    def pred(m):
        r = P[m]
        return dict(pt=P["pt"] * (1 + r["pt"] / 100), phi=(raw[:, 2] + r["phi"] / 1e3 + np.pi) % (2 * np.pi) - np.pi,
                    eta=np.arcsinh(np.sinh(raw[:, 1]) + r["cot"]), d0=true["d0"] + r["d0"], z0=raw[:, 4] + r["z0"] / 1e4)
    cfg = [("pt", r"$p_T$ [GeV]", (0, 200)), ("phi", r"$\phi$ [rad]", (-np.pi, np.pi)), ("eta", r"$\eta$", (-2.8, 2.8)),
           ("d0", r"$d_0$ [$\mu$m]", (-40, 40)), ("z0", r"$z_0$ [cm]", (-15, 15))]
    fig, ax = plt.subplots(2, 5, figsize=(7.2, 3.3))
    for row, (m, name) in enumerate((("fastfit", "FastFit"), ("nn", "+ 8×8 NN"))):
        pr = pred(m)
        for a, (k, lab, lim) in zip(ax[row], cfg):
            x, y = true[k], pr[k]
            inside = np.abs(y - x) < 1e6
            a.hist2d(x, np.clip(y, *lim), bins=70, range=[lim, lim], cmap="Blues", cmin=1, norm=matplotlib.colors.LogNorm(),
                     rasterized=True)
            a.plot(lim, lim, "k--", lw=0.6)
            if k == "d0":
                a.axhline(0, color="C3", lw=0.6, ls=":")
            s = stats(y[inside], x[inside])
            a.set_title(f"r {s['r']:.3f}, slope {s['slope']:.2f}", fontsize=6)
            a.set_xlim(*lim)
            a.set_ylim(*lim)
            a.set_aspect("equal")
            a.tick_params(labelsize=5)
            a.set_xlabel("true " + lab, fontsize=6)
            a.set_ylabel("pred. " + lab, fontsize=6)
            print(f"{name:9} {k:4} r {s['r']:.4f} slope {s['slope']:.3f}")
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.6, rect=(0.03, 0, 1, 1))
    for row, name in ((0, "FastFit"), (1, "FastFit + 8×8 NN")):
        pos = ax[row, 0].get_position()
        fig.text(0.008, (pos.y0 + pos.y1) / 2, name, rotation=90, va="center", fontsize=7, weight="bold")
    fig.savefig(HERE / "plots" / "pred_vs_true.pdf", dpi=200)
    fig.savefig(HERE / "plots" / "pred_vs_true.png", dpi=150)
    plt.close(fig)


def main():
    P = predictions(42)
    pred_vs_true(P)
    true = 1e4 * P["truth"][:, 3]
    nn, ff = true + P["nn"]["d0"], true + P["fastfit"]["d0"]
    z_true = P["truth"][:, 4]  # cm
    z_nn = z_true + 1e-4 * P["nn"]["z0"]
    eta = P["eta"]

    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.9))
    lim = 40
    for a, pred, name in ((ax[0, 0], ff, "FastFit"), (ax[0, 1], nn, "FastFit + 8×8 NN")):
        a.hist2d(true, np.clip(pred, -lim, lim), bins=[80, 80], range=[[-lim, lim], [-lim, lim]], cmap="Blues", cmin=1,
                 norm=matplotlib.colors.LogNorm())
        a.plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="perfect")
        a.axhline(0, color="C3", lw=0.8, ls=":", label="predict 0")
        a.set_xlabel(r"true $d_0$ [$\mu$m]")
        a.set_ylabel(r"predicted $d_0$ [$\mu$m]")
        a.set_title(name + (" (clipped at ±40)" if name == "FastFit" else ""), fontsize=8)
        a.set_aspect("equal")
    ax[0, 0].legend(fontsize=6, loc="upper left", frameon=False)

    # profile: mean prediction in bins of true d0, per eta band
    a = ax[0, 2]
    edges = np.arange(-30, 31, 5)
    mid = (edges[:-1] + edges[1:]) / 2
    a.plot(mid, mid, "k--", lw=0.8, label="perfect")
    a.axhline(0, color="C3", lw=0.8, ls=":", label="predict 0")
    for (name, lo, hi), c in zip(BANDS, ("C4", "C0", "C1")):
        m = (eta >= lo) & (eta < hi)
        prof = [np.mean(nn[m & (true >= l) & (true < h)]) if (m & (true >= l) & (true < h)).sum() >= 20 else np.nan
                for l, h in zip(edges[:-1], edges[1:])]
        a.plot(mid, prof, "o-", ms=3, color=c, label=f"NN, {name}")
    a.set_xlabel(r"true $d_0$ [$\mu$m]")
    a.set_ylabel(r"mean predicted $d_0$ [$\mu$m]")
    a.set_title("NN: average prediction vs truth", fontsize=8)
    a.legend(fontsize=5.5, frameon=False, loc="upper left")
    a.set_ylim(-30, 30)

    # distributions: how spread out are the predictions compared with the truth
    a = ax[1, 0]
    b = np.linspace(-40, 40, 81)
    a.hist(true, b, histtype="step", color="k", label="true $d_0$")
    a.hist(nn, b, histtype="stepfilled", alpha=0.5, color="C4", label="NN prediction")
    a.hist(np.clip(ff, -40, 40), b, histtype="step", color="0.5", label="FastFit (clipped)")
    a.set_xlabel(r"$d_0$ [$\mu$m]")
    a.set_ylabel("tracks")
    a.set_title("Distributions", fontsize=8)
    a.legend(fontsize=6, frameon=False)

    # NN prediction vs true d0, barrel only (where the NN has the most to work with)
    a = ax[1, 1]
    m = eta < 0.9
    a.scatter(true[m], nn[m], s=1, alpha=0.25, color="C0", rasterized=True)
    a.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    a.axhline(0, color="C3", lw=0.8, ls=":")
    s = stats(nn[m], true[m])
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_xlabel(r"true $d_0$ [$\mu$m]")
    a.set_ylabel(r"NN predicted $d_0$ [$\mu$m]")
    a.set_title(f"NN, barrel only: slope {s['slope']:.2f}, r {s['r']:.2f}", fontsize=8)

    # z0 for contrast: wide truth, NN tracks it one to one
    a = ax[1, 2]
    a.scatter(z_true, z_nn, s=1, alpha=0.2, color="C2", rasterized=True)
    a.plot([-15, 15], [-15, 15], "k--", lw=0.8)
    a.axhline(0, color="C3", lw=0.8, ls=":")
    a.set_xlim(-15, 15)
    a.set_ylim(-15, 15)
    a.set_aspect("equal")
    a.set_xlabel(r"true $z_0$ [cm]")
    a.set_ylabel(r"NN predicted $z_0$ [cm]")
    a.set_title(r"$z_0$ for contrast: not 0", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "d0_scatter.pdf", dpi=200)
    fig.savefig(HERE / "plots" / "d0_scatter.png", dpi=130)

    rows = []
    for name, lo, hi in BANDS:
        m = (eta >= lo) & (eta < hi)
        for meth, pred in (("FastFit", ff), ("8×8 NN", nn), ("predict 0", np.zeros_like(true))):
            if meth == "predict 0":
                rows.append(f"{name} & {meth} & 0 & 0 & 0 & {np.sqrt(np.mean(true[m] ** 2)):.2f} & -- \\\\")
                continue
            s = stats(pred[m], true[m])
            rmse = np.sqrt(np.mean((pred[m] - true[m]) ** 2))
            rows.append(f"{name} & {meth} & {s['r']:.2f} & {s['slope']:.2f} & {s['sd_ratio']:.2f} & {rmse:.2f} & {100 * s['sign']:.0f}\\% \\\\")
            print(f"{name:22} {meth:9} n={m.sum():5d} r {s['r']:.3f} slope {s['slope']:.3f} sd_ratio {s['sd_ratio']:.3f} "
                  f"r2 {s['r2']:.3f} rmse {rmse:.2f} sign {s['sign']:.3f}")
        rows.append(r"\midrule")
    (HERE / "tables" / "d0_scatter.tex").write_text("\n".join(rows[:-1]).replace("×", r"$\times$") + "\n")
    print("z0 NN:", stats(z_nn, z_true))


if __name__ == "__main__":
    main()
