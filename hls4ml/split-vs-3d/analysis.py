"""Tables and plots from fit3d.py's results/fits_{prompt,disp}.npz: FastFit vs geometric split vs joint 3D helix fit.
Writes tables/{methods,by_pt,corr}.tex, plots/core_vs_eta.pdf, plots/joint_minus_split.pdf.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/split-vs-3d/analysis.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
(HERE / "tables").mkdir(exist_ok=True), (HERE / "plots").mkdir(exist_ok=True)
NAMES = ("FastFit (Kasa + $z(s)$)", "split, geometric circle + $z(s)$", "joint 3D helix")
KEYS = ("pt", "eta", "phi", "d0", "z0")
UNIT = dict(pt=r"$\delta p_T/p_T$ [\%]", eta=r"$\delta\eta$ [$10^{-4}$]", phi=r"$\delta\phi$ [mrad]", d0=r"$\delta d_0$ [$\mu$m]",
            z0=r"$\delta z_0$ [$\mu$m]")
EDGES = np.round(np.arange(0, 2.61, 0.2), 2)
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def errs(f, t):
    return dict(pt=100 * (np.abs(t[:, 0]) / np.abs(f[:, 0]) - 1), eta=1e4 * (f[:, 1] - t[:, 1]), phi=1e3 * wrap(f[:, 2] - t[:, 2]),
                d0=1e4 * (f[:, 3] - t[:, 3]), z0=1e4 * (f[:, 4] - t[:, 4]))


def main():
    S = {}
    for tag in ("prompt", "disp"):
        D = np.load(HERE / "results" / f"fits_{tag}.npz")
        assert not np.isnan(D["fits"]).any()
        S[tag] = dict(E=[errs(D["fits"][:, m], D["truth"]) for m in range(3)], eta=D["eta"], pt=D["pt"])

    # table 1: core width (all / barrel / endcap) and median, per parameter and method; prompt, plus displaced d0
    lines = []
    for k in KEYS:
        for m, name in enumerate(NAMES):
            E, eta = S["prompt"]["E"][m][k], S["prompt"]["eta"]
            row = [s68(E), s68(E[eta < 0.9]), s68(E[eta >= 0.9]), np.median(E)]
            lines.append((UNIT[k] if m == 0 else "") + f" & {name} & " + " & ".join(f"{v:.3f}" for v in row) + r" \\")
        lines.append(r"\midrule")
    lines.pop()
    # displaced copies: a rigid shift moves every fit with the hits, so the errors must not change
    for m in range(3):
        print(NAMES[m], "d0 core prompt / displaced", s68(S["prompt"]["E"][m]["d0"]), s68(S["disp"]["E"][m]["d0"]))
    (HERE / "tables" / "methods.tex").write_text("\n".join(lines) + "\n")

    # table 2: per-track |joint - split| vs the split resolution, by true pT (prompt)
    E, pt = S["prompt"]["E"], S["prompt"]["pt"]
    lines = []
    for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        s = (pt >= lo) & (pt < hi)
        cells = []
        for k in ("pt", "phi", "d0", "z0"):
            cells += [f"{s68(E[1][k][s]):.3g}", f"{np.median(np.abs(E[2][k][s] - E[1][k][s])):.2g}"]
        lab = f"$\\geq${lo}" if np.isinf(hi) else f"{lo}--{hi}"
        lines.append(f"{lab} & {int(s.sum()):,} & " + " & ".join(cells) + r" \\")
    (HERE / "tables" / "by_pt.tex").write_text("\n".join(lines) + "\n")

    # table 3: r-phi x r-z error correlations (errors clipped at 5 core widths so a few outliers do not dominate)
    lines = []
    for m in (1, 2):
        X = np.stack([np.clip(E[m][k], -5 * s68(E[m][k]), 5 * s68(E[m][k])) for k in ("pt", "phi", "d0", "eta", "z0")])
        C = np.corrcoef(X)[:3, 3:]
        lines.append(f"{NAMES[m]} & " + " & ".join(f"{v:+.3f}" for v in C.ravel()) + r" \\")
    (HERE / "tables" / "corr.tex").write_text("\n".join(lines) + "\n")

    # plot 1: core width vs |eta|, three methods (prompt)
    fig, ax = plt.subplots(1, 5, figsize=(12, 2.8), layout="constrained")
    for a, k in zip(ax, KEYS):
        for m, (fmt, c) in enumerate((("o-", "0.3"), ("s--", "#0072B2"), ("x:", "#D55E00"))):
            for tag, alpha in (("prompt", 1.0),):  # displaced: identical (printed above)
                e, eta = S[tag]["E"][m][k], S[tag]["eta"]
                mid = (EDGES[:-1] + EDGES[1:]) / 2
                y = [s68(e[(eta >= lo) & (eta < hi)]) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
                a.plot(mid, y, fmt, color=c, ms=3.5, lw=1.1, alpha=alpha, label=NAMES[m] + (" (displaced)" if tag == "disp" else ""))
        a.set_yscale("log")
        a.set_xlabel(r"true $|\eta|$")
        a.set_title("core width of " + UNIT[k].replace(r"\%", "%"), fontsize=8.5)
        a.grid(True, which="both", ls=":", color="0.85")
    ax[3].legend(fontsize=6, frameon=False, loc="upper left")
    fig.savefig(HERE / "plots" / "core_vs_eta.pdf")
    fig.savefig(HERE / "plots" / "core_vs_eta.png", dpi=170)
    plt.close(fig)

    # plot 2: per-track |joint - split| in units of the split core width at that |eta|
    fig, ax = plt.subplots(figsize=(6.2, 2.8), layout="constrained")
    eta = S["prompt"]["eta"]
    bins = np.logspace(-9, 0, 64)
    for k, c in zip(KEYS, ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")):
        width = np.empty_like(eta)
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            s = (eta >= lo) & (eta < hi)
            width[s] = s68(E[1][k][s])
        r = np.abs(E[2][k] - E[1][k]) / width
        ax.hist(np.clip(r, 1.1e-9, None), bins=bins, histtype="step", lw=1.3, color=c, label=f"{UNIT[k].split(' [')[0]}: median {np.median(r):.1e}")
    ax.set_xscale("log")
    ax.set_xlabel(r"$|$joint $-$ split$|$ per track / split core width at that $|\eta|$")
    ax.set_ylabel("tracks")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.savefig(HERE / "plots" / "joint_minus_split.pdf")
    fig.savefig(HERE / "plots" / "joint_minus_split.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
