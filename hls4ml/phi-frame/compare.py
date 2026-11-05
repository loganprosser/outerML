"""Rotated vs global phi, the full test: 10 fresh seeds per version (run3.sh, runs10/), every parameter at 8x8 and 16x16 on its
chosen inputs (d0, z0, phi, eta: FastFit + inner-hit fits; pT: FastFit + per-hit offsets). Per net, the learning rate with the best
mean holdout NLL over the 10 seeds (as analysis.py). Per seed, holdout-calibrated fixed point, the deck's test sample:
  1 sigma resolution (P84.13 - P15.87) / 2 of estimate - truth: all |eta|, barrel (|eta| < 0.9), endcap, and per true-pT bin
  2 sigma resolution (P97.725 - P2.275) / 2, all |eta| (the tails)
Failed trainings (1 sigma resolution, all |eta|, more than 10% above the version's median) are counted and left out.
Difference: mean(global) / mean(rotated) - 1, in % of rotated (negative: global better); 95% interval from a two-level bootstrap
(seeds and test tracks, 2,000 resamplings); p from a permutation test of the version labels per seed (20,000 relabellings).
Writes tables/compare.{json,tex} and plots/compare.{png,pdf}.

Run from outerML after run3.sh (lnx4555: FC_CODE=$PWD/hls4ml/phi-frame/fc):
  python hls4ml/phi-frame/compare.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
from train import LRS  # noqa: E402  (fpga-config's, imported by analysis)

SEEDS, RUNS, TAG = tuple(range(11, 21)), HERE / f"runs10{A.TAG}", A.TAG  # PF_TAG=_reco: reco hits (run_reco.sh)
BASE = dict(d0="ff_cl", z0="ff_cl", phi="ff_cl", eta="ff_cl", pt="ff_local")
SIZES, CHOSEN = ("8x8", "16x16"), dict(d0="16x16", z0="8x8", phi="8x8", eta="8x8", pt="8x8")
VERSIONS = dict(rotated="", glob="_global")
PT = (0, 30, 65, 100, 135, np.inf)
NAME = dict(d0=(r"$d_0$", "µm", 1), z0=(r"$z_0$", "µm", 1), phi=(r"$\phi$", "mrad", 4), eta=(r"$\eta$", r"$10^{-4}$", 3),
            pt=(r"$p_T$", "GeV", 4))
s1 = lambda E: np.diff(np.percentile(E, [15.87, 84.13], axis=-1), axis=0)[0] / 2  # [nets, tracks] -> [nets]
s2 = lambda E: np.diff(np.percentile(E, [2.275, 97.725], axis=-1), axis=0)[0] / 2


def errors(t, size, s):
    """learning rate with the best mean holdout NLL; errors [seed, track] of the fixed-point nets"""
    f = lambda lr, sd, ext: RUNS / size / f"{t}_{s}_lr{lr:g}_seed{sd}.{ext}"
    hold = {lr: np.mean([json.loads(f(lr, sd, "json").read_text())["best_hold_nll"] for sd in SEEDS]) for lr in LRS}
    lr = min(hold, key=hold.get)
    d = A.DATA[A.TEST[t]]
    return lr, np.array([A.err(t, d, np.load(f(lr, sd, "npz"))[f"{A.TEST[t]}_fixq_pred_um"]) for sd in SEEDS])


def regions(d):
    out = {"all": np.ones(len(d["eta"]), bool), "barrel": d["eta"] < 0.9, "endcap": d["eta"] >= 0.9}
    for lo, hi in zip(PT, PT[1:]):
        out[f"pT {lo:g}-{hi:g} GeV" if np.isfinite(hi) else f"pT > {lo:g} GeV"] = (d["pt"] >= lo) & (d["pt"] < hi)
    return out


def metrics(E, reg):
    """per seed: 1 sigma resolution per region, and the 2 sigma resolution (all)"""
    return {r: s1(E[:, m]) for r, m in reg.items()} | {"2 sigma, all": s2(E)}


def one(job):
    t, size = job
    reg = regions(A.DATA[A.TEST[t]])
    lr, E = {}, {}
    for v, suf in VERSIONS.items():
        lr[v], E[v] = errors(t, size, BASE[t] + suf)
    per = {v: metrics(E[v], reg) for v in VERSIONS}
    ok = {v: per[v]["all"] <= 1.1 * np.median(per[v]["all"]) for v in VERSIONS}
    E = {v: E[v][ok[v]] for v in VERSIONS}
    mean = {v: {k: float(per[v][k][ok[v]].mean()) for k in per[v]} for v in VERSIONS}
    delta = {k: 100 * (mean["glob"][k] / mean["rotated"][k] - 1) for k in mean["rotated"]}
    rng = np.random.default_rng(0)
    boot = []
    n = len(next(iter(E.values()))[0])
    for _ in range(2000):
        i = rng.integers(0, n, n)
        sub = {v: E[v][rng.integers(0, len(E[v]), len(E[v]))][:, i] for v in VERSIONS}
        r = {k: m[i] for k, m in reg.items()}
        m = {v: {k: x.mean() for k, x in metrics(sub[v], r).items()} for v in VERSIONS}
        boot.append([100 * (m["glob"][k] / m["rotated"][k] - 1) for k in delta])
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    a, b = per["rotated"]["all"][ok["rotated"]], per["glob"]["all"][ok["glob"]]
    both, obs = np.r_[a, b], b.mean() / a.mean() - 1
    null = [(lambda p: p[len(a):].mean() / p[:len(a)].mean() - 1)(rng.permutation(both)) for _ in range(20_000)]
    return f"{t}|{size}", dict(lr=lr, failed={v: int((~ok[v]).sum()) for v in VERSIONS},
                               per_seed={v: {k: x.tolist() for k, x in per[v].items()} for v in VERSIONS}, mean=mean,
                               delta={k: [delta[k], float(lo), float(hi)] for k, lo, hi in zip(delta, *ci)},
                               p=float(np.mean(np.abs(null) >= abs(obs))))


def table(res):
    lines = []
    for t in NAME:
        name, unit, dec = NAME[t]
        for size in SIZES:
            r = res[f"{t}|{size}"]
            sem = {v: np.std(np.array(r["per_seed"][v]["all"])[np.array(r["per_seed"][v]["all"]) <= 1.1 * np.median(
                r["per_seed"][v]["all"])], ddof=1) / np.sqrt(len(SEEDS) - r["failed"][v]) for v in VERSIONS}
            dl, lo, hi = r["delta"]["all"]
            mark = r"$^\star$" if size == CHOSEN[t] else ""
            u = unit.replace("µ", r"\textmu ")
            lines.append(f"{name} [{u}] & ${size.replace('x', r'\times')}${mark} & "
                         f"{r['mean']['rotated']['all']:.{dec}f}$\\pm${sem['rotated']:.{dec}f} & "
                         f"{r['mean']['glob']['all']:.{dec}f}$\\pm${sem['glob']:.{dec}f} & "
                         f"${dl:+.2f}$ [${lo:+.2f}$, ${hi:+.2f}$] & {r['p']:.2f} & {r['failed']['rotated']} / {r['failed']['glob']} \\\\")
    (HERE / "tables" / f"compare{TAG}.tex").write_text("\n".join(lines) + "\n")


def plot(res):
    INK, MUTED, GRID = "#2b2b29", "#6b6b66", "#e6e6e2"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    keys = list(res[f"d0|{SIZES[0]}"]["delta"])
    label = lambda k: (k.replace("pT", "$p_T$").replace("-", "–") if k.startswith("pT") else k.replace("2 sigma", "2σ resolution"))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.6), sharey=True, constrained_layout=True)
    style = {"8x8": dict(marker="o", mfc=INK, dy=-0.15), "16x16": dict(marker="s", mfc="white", dy=0.15)}
    for ax, t in zip(axes.flat, NAME):
        lim = min(10.0, 1.1 * max(abs(v) for size in SIZES for k in keys for v in res[f"{t}|{size}"]["delta"][k][1:]))
        for size in SIZES:
            d = res[f"{t}|{size}"]["delta"]
            y = np.arange(len(keys)) + style[size]["dy"]
            x = np.array([d[k][0] for k in keys])
            err = np.array([[d[k][0] - d[k][1], d[k][2] - d[k][0]] for k in keys]).T
            ax.errorbar(x, y, xerr=err, fmt=style[size]["marker"], color=INK, mfc=style[size]["mfc"], ms=4, lw=1, capsize=0,
                        label=size.replace("x", "×"))
            for xi, yi in zip(x, y):  # beyond the +-10% window: a marker at the edge
                if abs(xi) > lim:
                    ax.plot(np.sign(xi) * lim, yi, marker=">" if xi > 0 else "<", color=INK, ms=5, clip_on=False)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(keys)), [label(k) for k in keys])
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("← global better    rotated better →", fontsize=7, color=MUTED)
        ax.set_title(f"{NAME[t][0]}  (chosen: {CHOSEN[t].replace('x', '×')})", fontsize=9)
    axes[0, 0].invert_yaxis()
    side = axes.flat[-1]
    side.axis("off")
    side.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper left", frameon=False, fontsize=8, title="net size",
                title_fontsize=8)
    side.text(0.0, 0.45, "global − rotated,\nin % of the rotated value\n(1σ resolution unless\nmarked 2σ)\n\n"
              f"mean of {len(SEEDS)} seeds per version;\nbars: 95% interval, seeds\nand test tracks resampled",
              fontsize=7.5, color=INK, va="top", transform=side.transAxes)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / "plots" / f"compare{TAG}.{ext}", dpi=220)


def main():
    with Pool(10) as pool:
        res = dict(pool.map(one, [(t, size) for t in NAME for size in SIZES]))
    (HERE / "tables" / f"compare{TAG}.json").write_text(json.dumps(res, indent=1))
    table(res)
    plot(res)
    for k, r in res.items():
        dl, lo, hi = r["delta"]["all"]
        print(f"{k:10s} rotated {r['mean']['rotated']['all']:.4g} | global {r['mean']['glob']['all']:.4g} | global - rotated "
              f"{dl:+.2f}% [{lo:+.2f}, {hi:+.2f}] p {r['p']:.2f} | failed {r['failed']} | lr {r['lr']}")


if __name__ == "__main__":
    main()
