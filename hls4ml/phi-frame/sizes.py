"""Rotated vs global phi input across net sizes, for each parameter's chosen inputs (d0, z0, phi, eta: FastFit + inner-hit fits;
pT: FastFit + per-hit offsets): 1 sigma resolution (all |eta|, holdout-calibrated fixed point, the deck's test samples) per seed
(dots) and the 3-seed median (line), learning rate picked on the holdout per size and input set (analysis.py). Seeds more than
25% above their median are drawn as a triangle at the top edge with their value. 4x4 is in sizes.json, not in the plot: most of
its z0 and eta nets do not train (they stay at FastFit's resolution) in both versions. Each panel spans at least +-4% of its
mid value, so equal relative gaps look equal in every panel.
Writes plots/sizes.{png,pdf} and tables/sizes.json.

Run from outerML after run2.sh (lnx4555: FC_CODE=$PWD/hls4ml/phi-frame/fc):
  python hls4ml/phi-frame/sizes.py
"""
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

SIZES = (4, 8, 16, 32, 64)
SHOWN = slice(1, None)  # not 4x4: most of its z0 and eta nets stay at FastFit, in both versions (sizes.json)
BASE = dict(d0="ff_cl", z0="ff_cl", phi="ff_cl", eta="ff_cl", pt="ff_local")
CHOSEN = dict(d0=16, z0=8, phi=8, eta=8, pt=8)
NAME = dict(d0=(r"$d_0$", "µm", 1), z0=(r"$z_0$", "µm", 1), phi=(r"$\phi$", "mrad", 3), eta=(r"$\eta$", r"$10^{-4}$", 2),
            pt=(r"$p_T$", "GeV", 3))
ARMS = (("rotated", "", "#2a78d6", "o", r"rotated $\phi'$: innermost hit at $\phi=0$ (now)", 0.93),
        ("global", "_global", "#eb6834", "s", r"global $\phi$: no rotation", 1.07))
INK, MUTED, GRID = "#2b2b29", "#6b6b66", "#e6e6e2"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def main():
    res = {}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7), constrained_layout=True)
    for ax, t in zip(axes.flat, NAME):
        name, unit, dec = NAME[t]
        ff = A.score(A.fastfit(t, A.DATA[A.TEST[t]]), A.DATA[A.TEST[t]])[0]
        vals = {}
        for arm, suf, *_ in ARMS:
            runs = [A.arm(t, f"{n}x{n}", BASE[t] + suf) for n in SIZES]
            vals[arm] = np.array([[v[0] for v in r["fixq"]] for r in runs])  # [size, seed]
            res[f"{t}|{arm}"] = dict(sizes=SIZES, lr=[r["lr"] for r in runs], seeds=vals[arm].tolist(),
                                     median=np.median(vals[arm], 1).tolist())
        shown = {arm: v[SHOWN] for arm, v in vals.items()}
        inl = np.concatenate([v[v <= 1.25 * np.median(v, 1, keepdims=True)] for v in shown.values()])
        lo, hi = inl.min(), inl.max()
        lo, hi = lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)
        mid, half = (lo + hi) / 2, max((hi - lo) / 2, 0.04 * (lo + hi) / 2)
        lo, hi = mid - half, mid + half
        for arm, suf, color, marker, label, dx in ARMS:
            v, x = shown[arm], np.array(SIZES[SHOWN]) * dx
            ax.scatter(np.repeat(x, 3), np.clip(v.ravel(), lo, hi), s=10, color=color, alpha=0.45, lw=0, zorder=2)
            ax.plot(x, np.median(v, 1), color=color, marker=marker, ms=5, lw=1.6, label=label, zorder=3)
            for xi, vi in zip(np.repeat(x, 3), v.ravel()):
                if vi > hi:
                    ax.plot(xi, hi, marker="^", color=color, ms=6, clip_on=False, zorder=4)
                    ax.annotate(f"{vi:.{dec}f}", (xi, hi), xytext=(6, -4), textcoords="offset points", ha="left",
                                fontsize=7, color=MUTED)
        ax.axvline(CHOSEN[t], color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.text(CHOSEN[t] * 1.08, lo, "chosen", color=MUTED, fontsize=7, va="bottom")
        ax.set_ylim(lo, hi)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES[SHOWN], [str(n) for n in SIZES[SHOWN]])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_title(f"{name}  (FastFit {ff:.{dec}f} {unit})", fontsize=9, loc="left")
        ax.set_ylabel(f"1σ resolution [{unit}]")
    leg = axes.flat[-1]
    leg.axis("off")
    leg.legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=8.5,
               title="FastFit's $\\phi$ input\n(dots: seeds; line: median of 3)", title_fontsize=8.5)
    fig.supxlabel(r"net size $n$ (two hidden layers of $n$ nodes)", fontsize=8.5, color=INK)
    (HERE / "plots").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / "plots" / f"sizes.{ext}", dpi=220)
    (HERE / "tables" / "sizes.json").write_text(json.dumps(res, indent=1))
    for t in NAME:
        r, g = np.array(res[f"{t}|rotated"]["median"]), np.array(res[f"{t}|global"]["median"])
        print(f"{t:4s} rotated {np.round(r, 4)} | global {np.round(g, 4)} | global - rotated {np.round(100 * (g / r - 1), 1)} % of rotated")
    perm_test(res)


def perm_test(res):
    """Is rotated better than global over the shown sizes? Statistic: mean over sizes of median(global) / median(rotated) - 1 [%];
    p: exact permutation test, the 6 seed values at each size relabelled 3 + 3 in all ways (20 per size); all five together:
    20,000 random relabellings."""
    lean = lambda rot, glo: 100 * np.mean([np.median(g) / np.median(q) - 1 for q, g in zip(rot, glo)])
    splits = lambda v: [(v[list(c)], v[[i for i in range(6) if i not in c]]) for c in itertools.combinations(range(6), 3)]
    every = []
    for t in NAME:
        rot, glo = (np.array(res[f"{t}|{arm}"]["seeds"])[SHOWN] for arm in ("rotated", "global"))
        every += list(zip(rot, glo))
        obs = lean(rot, glo)
        null = [lean(*zip(*c)) for c in itertools.product(*[splits(np.r_[q, g]) for q, g in zip(rot, glo)])]
        print(f"{t:4s} mean lean to rotated {obs:+.2f}% , p = {np.mean(np.abs(null) >= abs(obs) - 1e-12):.2f}")
    rng = np.random.default_rng(0)
    sp = [splits(np.r_[q, g]) for q, g in every]
    null = [lean(*zip(*[s[rng.integers(20)] for s in sp])) for _ in range(20_000)]
    obs = lean(*zip(*every))
    print(f"all  mean lean to rotated {obs:+.2f}% , p = {np.mean(np.abs(null) >= abs(obs)):.2f}")


if __name__ == "__main__":
    main()
