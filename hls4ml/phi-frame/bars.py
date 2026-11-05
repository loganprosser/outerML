"""Bar chart of the 10-seed test for the chosen nets: 1 sigma resolution, all |eta|, of FastFit, of the net with the rotated phi (now)
and of the net with the global phi (no rotation); nets: mean of 10 seeds, error bar +-1 standard error; panel title: global - rotated
with its 95% interval (compare.py). Writes plots/bars.{png,pdf}.

Run from outerML after compare.py (reads tables/compare.json; PF_TAG=_reco: reco hits, compare_reco.json -> bars_reco):
  python hls4ml/phi-frame/bars.py
"""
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

TAG = A.TAG
C = json.loads((HERE / "tables" / f"compare{TAG}.json").read_text())
NETS = (("d0", "16x16"), ("z0", "8x8"), ("phi", "8x8"), ("eta", "8x8"), ("pt", "8x8"))
NAME = dict(d0=(r"$d_0$", "µm", 2), z0=(r"$z_0$", "µm", 2), phi=(r"$\phi$", "mrad", 4), eta=(r"$\eta$", r"$10^{-4}$", 3),
            pt=(r"$p_T$", "GeV", 4))
BARS = (("FastFit", "#a3a39c"), ("rotated", "#2a78d6"), ("global", "#eb6834"))
minus = lambda s: s.replace("-", "−")
INK, MUTED, GRID = "#2b2b29", "#6b6b66", "#e6e6e2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def main():
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.9), constrained_layout=True)
    for ax, (t, size) in zip(axes, NETS):
        name, unit, dec = NAME[t]
        c = C[f"{t}|{size}"]
        seeds = {v: np.array(c["per_seed"][v]["all"]) for v in ("rotated", "glob")}
        vals = [A.s68(A.fastfit(t, A.DATA[A.TEST[t]])), c["mean"]["rotated"]["all"], c["mean"]["glob"]["all"]]
        sem = [0.0] + [seeds[v].std(ddof=1) / np.sqrt(len(seeds[v])) for v in ("rotated", "glob")]
        x = np.arange(3)
        ax.bar(x, vals, width=0.68, color=[col for _, col in BARS], yerr=sem, ecolor=INK, capsize=3, error_kw=dict(lw=1),
               zorder=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.02 * max(vals), f"{v:.{dec}f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        d, lo, hi = c["delta"]["all"]
        ax.set_title(minus(f"{name}  ({size.replace('x', '×')} net)\nglobal − rotated: {d:+.2f}%\n95% interval [{lo:+.1f}, {hi:+.1f}]%"),
                     fontsize=9, loc="center")
        ax.set_xticks(x, [b for b, _ in BARS], fontsize=8.5)
        ax.set_ylim(0, 1.12 * max(vals))
        ax.set_ylabel(f"1σ resolution [{unit}]")
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    zero = all(lo <= 0 <= hi for _, lo, hi in (C[f"{t}|{s}"]["delta"]["all"] for t, s in NETS))
    fig.suptitle(("Reco hits. " if TAG else "") + "Rotated vs global φ input: " + (
        "the same 1σ resolution for every parameter (10 seeds each; every 95% interval includes 0)" if zero else
        "1σ resolution per parameter (10 seeds each)"), fontsize=10)
    fig.text(0.5, -0.05, "rotated: FastFit's φ with each track turned so its innermost hit is at φ = 0 (now).   global: FastFit's φ, "
             "no rotation.\n1σ resolution = (P84.13 − P15.87)/2 of estimate − truth, all |η|, fixed point. Nets: mean of 10 seeds, "
             "error bar ±1 standard error. Negative difference: global better.", ha="center", fontsize=8, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / "plots" / f"bars{TAG}.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
