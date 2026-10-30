"""Plots and numbers for 'we need the hits - fall26.pptx' (build_deck.py), in the style of hls4ml/deck/make_deck_plots.py.
Sources: hls4ml/hits-signal (256x128 nets with and without hits, float) and hls4ml/fpga-config (FPGA-sized nets, fixed point
with holdout-calibrated integer bits). Per configuration the learning rate with the best mean holdout NLL; bar numbers are
3-seed means (as in the two summaries), per-track plots use the 3-seed mean prediction.
Writes plots/*.png and plots/numbers.json (every number quoted on the slides).

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/hits-deck/make_plots.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
HS, FC = HERE.parent / "hits-signal", HERE.parent / "fpga-config"
PLOTS = HERE / "plots"
SEEDS, LRS = (42, 1337, 2024), ("0.003", "0.001", "0.0003")
# pT groups, colors, markers and binning of deck/make_deck_plots.py
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
MARKERS = ("o", "s", "^", "D", "P")
ETA_EDGES = np.round(np.arange(0, 2.81, 0.2), 2)
MIN_TRACKS, BOOT = 20, 1000
C = dict(ff="0.65", nohits="0.25", hits="#0072B2", raw="#E69F00", inner="#CC79A7", prompt="#D55E00", zero="0.82", lut="#009E73")  # one per method
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
slope = lambda p, t: float(np.cov(p, t)[0, 1] / np.var(t, ddof=1))
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
NUM = {}


def runs(stem):
    """stem(lr, seed) -> path without suffix. The lr with the best mean holdout NLL; its 3 seeds' (json, npz)."""
    js = lambda lr, sd: json.loads(Path(f"{stem(lr, sd)}.json").read_text())
    lr = min(LRS, key=lambda lr: np.mean([js(lr, sd)["best_hold_nll"] for sd in SEEDS]))
    return [(js(lr, sd), np.load(f"{stem(lr, sd)}.npz")) for sd in SEEDS]


def seed_stat(rs, f):
    v = [f(r) for r in rs]
    return float(np.mean(v)), float(np.std(v))


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle=":", color="0.68")
    ax.set_axisbelow(True)


def bars(ax, labels, vals, errs, colors, fmt="{:.1f}", unit=" µm"):
    x = np.arange(len(vals))
    ax.bar(x, vals, yerr=errs, color=colors, width=0.62, capsize=4, error_kw=dict(lw=1, ecolor="0.3"))
    for xi, v, e in zip(x, vals, errs):
        ax.text(xi, v + (e or 0) + 0.015 * ax.get_ylim()[1], fmt.format(v) + unit, ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax.set_xticks(x, labels)
    style(ax)


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=240)
    plt.close(fig)


# ------------------------------------------------------------------ data
def hs_test(tag):
    d = np.load(HS / "data" / f"test_{tag}.npz")
    return dict(true=1e4 * d["y"], ff=1e4 * d["X"][:, 3], eta=d["eta"], pt=d["pt"])


def fc_test(tag):
    d = np.load(FC / "data" / f"test_{tag}.npz")
    return dict(d0=1e4 * d["d0"], z0=1e4 * d["z0"], ff_d0=1e4 * d["X"][:, 3], ff_z0=1e4 * d["X"][:, 4], eta=d["eta"], pt=d["pt"],
                cl_d0=1e4 * d["X"][:, 3] + d["X"][:, 59], cl_z0=1e4 * d["X"][:, 4] + d["X"][:, 61], X=d["X"], c_t=d["c_t"],
                eta_t=d["eta_t"], phi_t=d["phi_t"])


def binned(P, values):
    """deck/make_deck_plots.py 'measured': sample SD of the signed residuals per (pT group, |eta| bin), 16-84% bootstrap"""
    rng = np.random.default_rng(42)
    out = []
    for g, (plo, phi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        in_pt = (P["pt"] >= plo) & (P["pt"] < phi)
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            m = in_pt & (P["eta"] >= elo) & (P["eta"] < ehi)
            n = int(m.sum())
            if n < MIN_TRACKS:
                continue
            v = values[m]
            boot = np.std(v[rng.integers(0, n, (BOOT, n))], axis=1, ddof=1)
            out.append(dict(group=g, eta=(elo + ehi) / 2, n=n, value=float(np.std(v, ddof=1)), ci=np.quantile(boot, (0.16, 0.84))))
    return out


def within(rs, tag, y, pt):
    """fraction of tracks with |prediction - target| < 1 and 2 of the net's own predicted sigma (fixed point), per seed and 3-seed mean;
    all tracks, then per true-pT group. An exact Gaussian sigma gives 0.683 and 0.954."""
    out = []
    for lo, hi in [(0, np.inf)] + list(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        m = (pt >= lo) & (pt < hi)
        f = [[float(np.mean(np.abs(r[f"{tag}_fixq_pred_um"][m] - y[m]) < k * r[f"{tag}_fixq_sigma_um"][m])) for k in (1, 2)] for _, r in rs]
        out.append(dict(lo=lo, hi=hi, n=int(m.sum()), within1=float(np.mean(f, 0)[0]), within2=float(np.mean(f, 0)[1]), seeds=f))
    return out


def plot_by_pt(rows, ylim, ylabel, title, name):
    """deck/make_deck_plots.py plot_by_pt (same figure size, axes and legend)"""
    fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")  # shown ~6.1 in wide: text near its nominal size
    for g, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        sub = [r for r in rows if r["group"] == g]
        x, y = np.array([r["eta"] for r in sub]), np.array([r["value"] for r in sub])
        ci = np.array([r["ci"] for r in sub])
        lab = rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T={lo:g}$–{hi:g} GeV"
        ax.errorbar(x, y, yerr=np.vstack((y - ci[:, 0], ci[:, 1] - y)), fmt=MARKERS[g] + "-", color=COLORS[g],
                    linewidth=1.8, markersize=5, capsize=2.3, label=f"{lab} · N={sum(r['n'] for r in sub)}")
    ax.set_yscale("log")
    ax.set_xlim(0, 3)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(0, 3.01, 0.4))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvline(2.8, color="0.55", linestyle="--", linewidth=0.8)
    ax.axvspan(2.8, 3.0, color="0.95", zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=9.5)
    save(fig, name)


# ------------------------------------------------------------------ part 1: what we had wrong
def part1():
    plt.rcParams.update({"font.size": 13})
    Tp, Td = hs_test("prompt"), hs_test("disp")
    hs = lambda regime, s: runs(lambda lr, sd: HS / "runs" / f"{regime}_{s}_lr{lr}_seed{sd}")
    rmse = lambda p, T: float(np.sqrt(np.mean((p - T["true"]) ** 2)))

    # 1. prompt-trained nets: hits did not help
    P = {s: hs("prompt", s) for s in ("ff", "ff_raw")}
    zero = rmse(np.zeros_like(Tp["true"]), Tp)
    ff, raw = (seed_stat(P[s], lambda r: rmse(r[1]["prompt_pred_um"], Tp)) for s in ("ff", "ff_raw"))
    NUM["prompt_rmse"] = dict(zero=zero, ff=ff, raw=raw)
    fig, ax = plt.subplots(figsize=(11.4, 3.3), layout="constrained")
    labs = ("guess $d_0=0$\nfor every track", "net on FastFit's\n5 numbers", "same net\n+ the hits (x, y, z)")
    y = np.arange(3)[::-1]
    ax.barh(y, (zero, ff[0], raw[0]), xerr=(0, ff[1], raw[1]), color=(C["zero"], C["nohits"], C["raw"]), height=0.6, capsize=4)
    for yi, v in zip(y, (zero, ff[0], raw[0])):
        ax.text(v + 0.08, yi, f"{v:.2f} µm", va="center", fontsize=14, fontweight="bold")
    ax.set_yticks(y, labs)
    ax.set_xlim(0, 10.5)
    ax.set_xlabel(r"$d_0$ RMSE on prompt test tracks [$\mu$m]  (256×128 nets trained on prompt tracks)")
    style(ax, "x")
    save(fig, "p01_prompt_bars.png")

    # 2. + 3. the prompt-trained net predicts ~0; flat-trained, the same net measures
    D = {s: hs("disp", s) for s in ("ff", "ff_raw", "ff_local")}
    pp = np.mean([r[1]["disp_pred_um"] for r in P["ff"]], 0)
    pd = np.mean([r[1]["disp_pred_um"] for r in D["ff"]], 0)
    NUM["collapse"] = dict(slope_disp=slope(pp, Td["true"]), slope_prompt=seed_stat(P["ff"], lambda r: slope(r[1]["prompt_pred_um"], Tp["true"]))[0],
                           flat_slope_disp=slope(pd, Td["true"]),
                           flat_slope_prompt=seed_stat(D["ff"], lambda r: slope(r[1]["prompt_pred_um"], Tp["true"]))[0],
                           true_prompt_sd=float(np.std(Tp["true"])), ff_core=s68(Tp["ff"] - Tp["true"]))

    def scatter(ax, p, color, title):
        ax.scatter(Td["true"], np.clip(p, -2400, 2400), s=2, alpha=0.25, lw=0, color=color, rasterized=True)
        ax.plot([-2000, 2000], [-2000, 2000], "k--", lw=1)
        ax.set_xlim(-2100, 2100), ax.set_ylim(-2400, 2400)
        ax.set_xlabel(r"true $d_0$ [$\mu$m]"), ax.set_ylabel(r"predicted $d_0$ [$\mu$m]")
        ax.set_title(title, fontsize=13)
        ax.grid(alpha=0.25)

    fig, ax = plt.subplots(figsize=(6.0, 4.4), layout="constrained")
    scatter(ax, pp, C["prompt"], f"trained on prompt tracks: slope {NUM['collapse']['slope_disp']:.2f}")
    save(fig, "p02_collapse.png")
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.4), layout="constrained")
    scatter(ax[0], pp, C["prompt"], f"trained on prompt tracks: slope {NUM['collapse']['slope_disp']:.2f}")
    scatter(ax[1], pd, C["nohits"], f"trained on flat ±2 mm $d_0$: slope {NUM['collapse']['flat_slope_disp']:.2f}")
    save(fig, "p03_measure.png")

    # 4. the leak: same 32x32 net on FastFit's 5 numbers, old rigid shift vs re-propagated hits (fixed point)
    Q = json.loads((HERE.parent / "summary" / "tables" / "size_quant.json").read_text())
    old = next(r for r in Q["rows"] if (r["inputs"], r["arch"]) == ("ff_only", "32x32"))["prec"]["ref"]
    R = json.loads((FC / "tables" / "results.json").read_text())
    new = R["results"]["32x32|d0|ff"]["disp_fixq"]
    F = R["ref"]["disp"]["d0"]
    NUM["leak"] = dict(old=(old["disp_core"][0], old["disp_core_barrel"][0]), new=(new["core"], new["core_barrel"]), ff=(F["core"], F["core_barrel"]))
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.1), layout="constrained")
    for a, i, lab, top in zip(ax, (0, 1), (r"all $|\eta|$", r"barrel $|\eta|<0.9$"), (60, 20)):
        a.set_ylim(0, top)
        bars(a, ("FastFit", "32×32 on FastFit,\nold shift (leaky)", "32×32 on FastFit,\nleak-free shift"), [NUM["leak"][k][i] for k in ("ff", "old", "new")],
             (0, 0, 0), (C["ff"], C["prompt"], C["nohits"]))
        a.set_title(lab, fontsize=13)
        a.set_ylabel(r"$d_0$ 1σ resolution [$\mu$m]")
    save(fig, "p04_leak.png")
    return D, Td, Tp


# ------------------------------------------------------------------ part 2: the fair test
def part2(D, Td):
    plt.rcParams.update({"font.size": 13})
    met = lambda q: (lambda r: s68((r[1]["disp_pred_um"] - Td["true"])[q]))
    b = Td["eta"] < 0.9
    allq = np.ones_like(b)
    S = {s: {k: seed_stat(D[s], met(q)) for k, q in (("all", allq), ("barrel", b))} for s in D}
    Fq = {k: s68((Td["ff"] - Td["true"])[q]) for k, q in (("all", allq), ("barrel", b))}
    NUM["fair"] = dict(fastfit=Fq, **S)
    NUM["fair"]["prompt_slope"] = {s: seed_stat(D[s], lambda r: slope(r[1]["prompt_pred_um"], hs_test("prompt")["true"]))[0] for s in D}

    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
    for a, k, top, lab in zip(ax, ("all", "barrel"), (60, 20), (r"all $|\eta|$", r"barrel $|\eta|<0.9$")):
        a.set_ylim(0, top)
        bars(a, ("FastFit", "256×128\nwithout hits", "256×128\nwith hits"), (Fq[k], S["ff"][k][0], S["ff_local"][k][0]),
             (0, S["ff"][k][1], S["ff_local"][k][1]), (C["ff"], C["nohits"], C["hits"]))
        a.set_title(lab, fontsize=13)
        a.set_ylabel(r"$d_0$ 1σ resolution [$\mu$m]")
    save(fig, "p06_barrel_gain.png")

    # 7. raw coordinates vs um offsets: one barrel prompt track (6 hits, pT 42 GeV, FastFit d0 off by 29 um)
    d = np.load(FC / "data" / "test_prompt.npz")
    i = 180
    X = d["X"][i]
    xy = X[5:35].reshape(6, 5)[:, :2]
    r, dxy = X[35:59:4], X[36:59:4]
    NUM["track"] = dict(pt=float(d["pt"][i]), eta=float(d["eta"][i]), ff_err=float(1e4 * (X[3] - d["d0"][i])), dxy=dxy.tolist(), r=r.tolist())
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 4.2), layout="constrained", gridspec_kw=dict(width_ratios=(1.15, 1, 1.05)))
    A = np.c_[xy, np.ones(6)]
    a_, b_, c_ = np.linalg.lstsq(A, -(xy ** 2).sum(1), rcond=None)[0]
    xc, yc = -a_ / 2, -b_ / 2
    R0 = np.sqrt(xc * xc + yc * yc - c_)
    th = np.linspace(*np.sort(np.arctan2(xy[[0, -1], 1] - yc, xy[[0, -1], 0] - xc)), 100)
    ax[0].plot(xc + R0 * np.cos(th), yc + R0 * np.sin(th), "-", color=C["ff"], lw=2, label="FastFit circle")
    ax[0].plot(*xy.T, "o", color=C["raw"], ms=8, label="hits")
    ax[0].set_xlim(0, 120), ax[0].set_ylim(-20, 20)
    ax[0].set_xlabel("x [cm]"), ax[0].set_ylabel("y [cm]")
    ax[0].set_title("raw hits: what the net saw", fontsize=13)
    ax[0].legend(frameon=False, fontsize=11, loc="lower left")
    style(ax[0], "both")
    ax[1].axhline(0, color=C["ff"], lw=2)
    ax[1].vlines(r, 0, dxy, color=C["hits"], lw=2.5)
    ax[1].plot(r, dxy, "o", color=C["hits"], ms=8)
    ax[1].set_xlim(0, 120), ax[1].set_ylim(-6, 6)
    ax[1].set_xlabel("hit radius [cm]"), ax[1].set_ylabel(r"offset from the FastFit circle [$\mu$m]")
    ax[1].set_title("the same hits as offsets", fontsize=13)
    style(ax[1], "both")
    k = ("ff", "ff_raw", "ff_local")
    ax[2].set_ylim(0, 20)
    bars(ax[2], ("no hits", "+ raw\nx, y, z", "+ offsets"), [S[s]["barrel"][0] for s in k], [S[s]["barrel"][1] for s in k],
         (C["nohits"], C["raw"], C["hits"]))
    ax[2].set_ylabel(r"barrel $d_0$ 1σ resolution [$\mu$m]")
    ax[2].set_title("256×128 net, barrel", fontsize=13)
    save(fig, "p07_offsets.png")

    # 8. every pT bin (barrel, displaced test, 3-seed mean predictions)
    pr = {s: np.mean([r[1]["disp_pred_um"] for r in D[s]], 0) for s in ("ff", "ff_local")}
    rows = []
    for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        m = b & (Td["pt"] >= lo) & (Td["pt"] < hi)
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), fastfit=s68(Td["ff"][m] - Td["true"][m]),
                         **{s: s68(pr[s][m] - Td["true"][m]) for s in pr}))
    NUM["by_pt"] = rows
    fig, ax = plt.subplots(figsize=(11.4, 4.3), layout="constrained")
    x = np.arange(len(rows))
    for key, lab, c, mk in (("fastfit", "FastFit", C["ff"], "o"), ("ff", "net without hits", C["nohits"], "s"), ("ff_local", "net with hits", C["hits"], "D")):
        ax.plot(x, [r[key] for r in rows], mk + ("--" if key == "fastfit" else "-"), color=c, lw=2, ms=8, label=lab,
                mfc="white" if key == "fastfit" else c, zorder=3 if key == "fastfit" else 2)
    for xi, r in zip(x, rows):  # left of each point, below the line coming in from the left
        ax.text(xi - 0.09, r["ff_local"] * 0.97, f"{100 * (r['ff_local'] / r['ff'] - 1):+.0f}%", color=C["hits"], fontsize=13,
                fontweight="bold", va="top", ha="right")
    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(rows) - 0.7)
    ax.set_xticks(x, [f"{r['lo']}–{r['hi']:g}" if np.isfinite(r["hi"]) else f"≥{r['lo']}" for r in rows])
    ax.set_xlabel(r"true $p_T$ [GeV]"), ax.set_ylabel(r"barrel $d_0$ 1σ resolution [$\mu$m]")
    ax.set_ylim(4, 120)
    ax.set_yticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
    ax.legend(frameon=False, fontsize=12)
    style(ax)
    save(fig, "p08_by_pt.png")


# ------------------------------------------------------------------ part 3: what to build
def part3():
    plt.rcParams.update({"font.size": 13})
    R = json.loads((FC / "tables" / "results.json").read_text())
    res, ref = R["results"], R["ref"]
    T = {tag: fc_test(tag) for tag in ("prompt", "disp")}
    NUM["fc"] = dict(ref=ref, z0_offset=R["z0_offset_um"], coverage=R["coverage"],
                     chosen={k: res[k] for k in ("16x16|d0|ff_cl", "8x8|z0|ff_cl", "16x16|d0|ff", "32x32|d0|ff_xy_cl", "16x16|z0|ff_cl",
                                                    "4x4|d0|ff_xy_cl", "4x4|z0|ff_z_cl")})

    # 8b. a better fit does not help (split-vs-3d): FastFit, geometric circle + line, joint 3D helix fit; prompt test
    Fz = np.load(HERE.parent / "split-vs-3d" / "results" / "fits_prompt.npz")
    e3 = 1e4 * (Fz["fits"][:, :, 3] - Fz["truth"][:, None, 3])
    bz = Fz["eta"] < 0.9
    X = T["prompt"]["X"]
    m = X[:, 38:59:4] > 0.5
    hit_rms = np.sqrt(np.where(m, X[:, 36:59:4] ** 2, 0).sum(1) / m.sum(1))  # per track, xy offsets from FastFit's circle
    NUM["fit"] = dict(core=[s68(e3[:, k]) for k in range(3)], core_barrel=[s68(e3[bz, k]) for k in range(3)], hit_rms_median=float(np.median(hit_rms)))
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
    for a, q, top, lab in zip(ax, ("core", "core_barrel"), (60, 20), (r"all $|\eta|$", r"barrel $|\eta|<0.9$")):
        a.set_ylim(0, top)
        bars(a, ("FastFit\n(algebraic circle)", "geometric circle\n+ line", "joint 3D\nhelix fit"), NUM["fit"][q], (0, 0, 0),
             (C["ff"], C["ff"], C["ff"]))
        a.set_title(lab, fontsize=13)
        a.set_ylabel(r"$d_0$ 1σ resolution [$\mu$m]")
    save(fig, "p08b_fit.png")

    # 9. the innermost hits alone beat FastFit
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
    for a, t, tag, top in zip(ax, ("d0", "z0"), ("disp", "prompt"), (60, 130)):
        F, Cl = ref[tag][t], ref[tag][f"{t}_classic"]
        a.set_ylim(0, top)
        x = np.arange(2)
        a.bar(x - 0.19, (F["core"], F["core_barrel"]), 0.36, color=C["ff"], label="FastFit (all hits, equal weight)")
        a.bar(x + 0.19, (Cl["core"], Cl["core_barrel"]), 0.36, color=C["inner"], label="2 innermost hits only")
        for xi, v in zip(np.r_[x - 0.19, x + 0.19], (F["core"], F["core_barrel"], Cl["core"], Cl["core_barrel"])):
            a.text(xi, v + 0.015 * top, f"{v:.1f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
        a.set_xticks(x, (r"all $|\eta|$", r"barrel $|\eta|<0.9$"))
        a.set_ylabel(f"${t[0]}_0$ 1σ resolution [$\\mu$m]")
        a.set_title(f"${t[0]}_0$, " + ("circle with FastFit's radius" if t == "d0" else "straight line in z(s)"), fontsize=13)
        a.legend(frameon=False, fontsize=11, loc="upper right")
        style(a)
    save(fig, "p09_inner.png")

    # 10. d0 core vs DSPs: a 16x16 on FastFit + inner-hit fits is enough
    sizes = ("4x4", "8x8", "16x16", "32x32", "64x64")
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained")
    for a, q, lab in zip(ax, ("core", "core_barrel"), (r"all $|\eta|$", r"barrel $|\eta|<0.9$")):
        for s, name, c, mk in (("ff", "net without hits", C["nohits"], "s"), ("ff_cl", "+ inner-hit fits", C["inner"], "^"),
                               ("ff_local_cl", "+ inner-hit fits + all hit offsets", C["hits"], "D")):
            ks = [f"{sz}|d0|{s}" for sz in sizes if f"{sz}|d0|{s}" in res]
            a.errorbar([res[k]["dsp"] for k in ks], [res[k]["disp_fixq"][q] for k in ks], [res[k]["disp_fixq_sd"][q] for k in ks],
                       fmt=mk + "-", color=c, ms=7, lw=1.8, capsize=3, label=name)
        k = "16x16|d0|ff_cl"
        a.plot(res[k]["dsp"], res[k]["disp_fixq"][q], "o", ms=20, mfc="none", mec="k", mew=1.5)
        a.annotate(f"16×16, {res[k]['dsp']} DSP", (res[k]["dsp"], res[k]["disp_fixq"][q]), xytext=(-20, -34), textcoords="offset points",
                   fontsize=12, ha="center")
        a.axhline(ref["disp"]["d0"][q], color=C["ff"], ls="--", lw=1.5)
        a.text(2800, ref["disp"]["d0"][q], "FastFit", va="bottom", ha="right", fontsize=11, color="0.4")
        a.axhline(ref["disp"]["d0_classic"][q], color=C["inner"], ls="-.", lw=1.2)
        a.text(2800, ref["disp"]["d0_classic"][q], "inner-hit circle, no net", va="bottom", ha="right", fontsize=11, color=C["inner"])
        a.set_xscale("log")
        a.set_xlim(4, 3000)
        a.set_ylim(*((30, 62) if q == "core" else (11.5, 21)))
        a.set_xlabel("DSPs for the d0 net (VU13P: 12,288)")
        a.set_ylabel(r"$d_0$ 1σ resolution [$\mu$m]")
        a.set_title(lab, fontsize=13)
        style(a, "both")
    ax[0].legend(frameon=False, fontsize=10.5, loc="upper left")
    save(fig, "p10_pareto.png")

    # 11. + 12. resolution vs |eta| by pT, FastFit vs the chosen nets (old-deck style), fixed point
    plt.rcParams.update({"font.size": 11.5})
    mean_pred = lambda size, t, s, tag: np.mean([r[1][f"{tag}_fixq_pred_um"] for r in
                                                 runs(lambda lr, sd: FC / "runs" / size / f"{t}_{s}_lr{lr}_seed{sd}")], 0)
    Td, Tp = T["disp"], T["prompt"]
    d0n = mean_pred("16x16", "d0", "ff_cl", "disp")
    z0n = Tp["ff_z0"] + mean_pred("8x8", "z0", "ff_cl", "prompt")
    um = r"[$\mu$m]"
    rows = dict(d0=(binned(Td, Td["ff_d0"] - Td["d0"]), binned(Td, d0n - Td["d0"])), z0=(binned(Tp, Tp["ff_z0"] - Tp["z0"]), binned(Tp, z0n - Tp["z0"])))
    plot_by_pt(rows["d0"][0], (0.7, 1000), rf"Measured FastFit residual SD $\hat\sigma_{{d_0}}$ {um}",
               r"FastFit $d_0$, displaced (flat ±2 mm) test tracks", "p11_d0_ff.png")
    plot_by_pt(rows["d0"][1], (0.7, 1000), rf"Measured NN residual SD $\hat\sigma_{{d_0}}$ {um}",
               r"16×16 NN on FastFit + inner-hit fits, displaced test", "p11_d0_net.png")
    plot_by_pt(rows["z0"][0], (5, 5000), rf"Measured FastFit residual SD $\hat\sigma_{{z_0}}$ {um}",
               r"FastFit $z_0$, prompt test tracks", "p12_z0_ff.png")
    plot_by_pt(rows["z0"][1], (5, 5000), rf"Measured NN residual SD $\hat\sigma_{{z_0}}$ {um}",
               r"8×8 NN on FastFit + inner-hit fits, prompt test", "p12_z0_net.png")
    NUM["bins"] = {}
    for t, (ff_rows, nn_rows) in rows.items():  # per (pT, |eta|) bin: is the net's SD below FastFit's?
        ffv = {(r["group"], r["eta"]): r for r in ff_rows}
        pairs = [(ffv[(r["group"], r["eta"])], r) for r in nn_rows]
        worse = [dict(pt=PT_EDGES[a["group"]], eta=a["eta"], n=a["n"], ff=a["value"], net=b["value"]) for a, b in pairs if b["value"] >= a["value"]]
        NUM["bins"][t] = dict(total=len(pairs), better=len(pairs) - len(worse), worse=worse)
    NUM["within_sigma"] = dict(d0=within(runs(lambda lr, sd: FC / "runs" / "16x16" / f"d0_ff_cl_lr{lr}_seed{sd}"), "disp", Td["d0"], Td["pt"]),
                               z0=within(runs(lambda lr, sd: FC / "runs" / "8x8" / f"z0_ff_cl_lr{lr}_seed{sd}"), "prompt", Tp["z0"] - Tp["ff_z0"], Tp["pt"]))
    for t, tag in (("d0", "disp"), ("z0", "prompt")):  # the same count as fpga-config/analysis.py's coverage
        assert np.allclose([NUM["within_sigma"][t][0][k] for k in ("within1", "within2")], R["coverage"][f"{t}|{tag}"]), t
    b = Td["eta"] < 0.9
    NUM["d0_by_pt_barrel"] =[dict(lo=lo, ff=s68((Td["ff_d0"] - Td["d0"])[m]), net=s68((d0n - Td["d0"])[m]))
                              for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]) for m in [b & (Td["pt"] >= lo) & (Td["pt"] < hi)]]


# ------------------------------------------------------------------ part 4: phi, pT, eta (fpga-config: same data, recipe, fixed point)
OTHER = (("phi", "φ", "mrad"), ("pt", "pT", "%"), ("eta", "η", "×10⁻⁴"))
O_SIZES, O_SETS = ("8x8", "16x16"), ("ff", "ff_cl", "ff_local", "ff_local_cl")


def module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def part4():
    fct = module("fc_train", FC / "train.py")  # target(): phi urad, pt % of FastFit's curvature, eta 1e-4 (truth - FastFit)
    T = {tag: dict(np.load(FC / "data" / f"test_{tag}.npz")) for tag in ("prompt", "disp")}
    ho = dict(np.load(FC / "data" / "hold_disp.npz"))

    def err(t, d, p):
        """error of FastFit + correction p: phi [mrad], pT_pred / pT_true - 1 [%], eta [1e-4]"""
        y = fct.target(d, t)
        return 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)

    def met(t, tag, p):
        e, b = err(t, T[tag], p), T[tag]["eta"] < 0.9
        out = dict(core=s68(e), core_barrel=s68(e[b]), core_endcap=s68(e[~b]), bias=float(np.median(e)))
        if t == "pt":  # also in GeV: pT_pred - pT_true
            g = e / 100 * T[tag]["pt"]
            out.update(gev=s68(g), gev_barrel=s68(g[b]))
        return out

    # zero-DSP option: median correction per FastFit |eta| bin, measured on the holdout tracks (a lookup table)
    edges = np.r_[np.arange(0, 2.61, 0.2), np.inf]
    lut = lambda t, d: np.array([np.median(fct.target(ho, t)[m]) if m.sum() > 20 else 0.0 for m in
                                 [(np.abs(ho["X"][:, 1]) >= lo) & (np.abs(ho["X"][:, 1]) < hi) for lo, hi in zip(edges[:-1], edges[1:])]]
                                )[np.clip(np.digitize(np.abs(d["X"][:, 1]), edges) - 1, 0, len(edges) - 2)]
    O = {}
    for t, _, _ in OTHER:
        O[t] = dict(fastfit={tag: met(t, tag, np.zeros(len(T[tag]["d0"]))) for tag in T},
                    lut={tag: met(t, tag, lut(t, T[tag])) for tag in T})
        for size in O_SIZES:
            for st in O_SETS:
                rs = runs(lambda lr, sd: FC / "runs" / size / f"{t}_{st}_lr{lr}_seed{sd}")
                m = {tag: [met(t, tag, r[1][f"{tag}_fixq_pred_um"]) for r in rs] for tag in T}
                O[t][f"{size}|{st}"] = dict(dsp=rs[0][0]["dsp"], lr=rs[0][0]["lr"],
                                            **{tag: {q: (float(np.mean([x[q] for x in m[tag]])), float(np.std([x[q] for x in m[tag]])))
                                                     for q in m[tag][0]} for tag in T})
        print(t, "FastFit", {k: round(v, 4) for k, v in O[t]["fastfit"]["disp"].items()}, "| LUT", {k: round(v, 4) for k, v in O[t]["lut"]["disp"].items()})
        for k, v in O[t].items():
            if "|" in k:
                print(f"  {k:18} {v['dsp']:4} DSP  disp core {v['disp']['core'][0]:.4f}±{v['disp']['core'][1]:.4f} barrel "
                      f"{v['disp']['core_barrel'][0]:.4f} endcap {v['disp']['core_endcap'][0]:.4f} bias {v['disp']['bias'][0]:+.4f} | prompt core "
                      f"{v['prompt']['core'][0]:.4f} barrel {v['prompt']['core_barrel'][0]:.4f}")
    NUM["other"] = O
    d, ae = T["disp"], np.abs(T["disp"]["X"][:, 1])
    NUM["pt_bias_by_eta"] = [(lo, float(np.median(err("pt", d, np.zeros(len(ae)))[(ae >= lo) & (ae < lo + 0.4)]))) for lo in np.arange(0, 2.41, 0.4)]
    CH = NUM["other_choice"] = dict(phi="8x8|ff_cl", eta="8x8|ff_cl", pt="8x8|ff_local")  # picked from the scan printed above

    # 13. + 14. phi, eta, pT vs |eta| by pT, FastFit vs the chosen nets, as d0 and z0 in part3 (fixed point, displaced test); pT in GeV
    plt.rcParams.update({"font.size": 11.5})
    d = T["disp"]
    P = dict(pt=d["pt"], eta=d["eta"])
    U = dict(phi=(r"\phi", "mrad", "8×8 NN on FastFit + inner-hit fits"), eta=(r"\eta", r"$10^{-4}$", "8×8 NN on FastFit + inner-hit fits"),
             pt=(r"p_T", "GeV", "8×8 NN on FastFit + hit offsets"))
    for t, name, _ in OTHER:
        size, st = CH[t].split("|")
        rs = runs(lambda lr, sd: FC / "runs" / size / f"{t}_{st}_lr{lr}_seed{sd}")
        p = np.mean([r[1]["disp_fixq_pred_um"] for r in rs], 0)
        NUM["within_sigma"][t] = within(rs, "disp", fct.target(d, t), d["pt"])  # sigma is in the target's units (pT: % of the curvature)
        scale = d["pt"] / 100 if t == "pt" else 1  # pT: (pT_pred / pT_true - 1) [%] -> pT_pred - pT_true [GeV]
        ef, en = scale * err(t, d, 0 * p), scale * err(t, d, p)
        ff_rows, nn_rows = binned(P, ef), binned(P, en)
        v = [r["value"] for r in ff_rows + nn_rows]
        ylim = (10 ** np.floor(np.log10(min(v) / 1.5)), 10 ** np.ceil(np.log10(max(v) * 1.5)))
        sym, unit, net = U[t]
        for rows, who, title in ((ff_rows, "FastFit", f"FastFit ${sym}$, displaced (flat ±2 mm) test tracks"), (nn_rows, "NN", f"{net}, displaced test")):
            plot_by_pt(rows, ylim, rf"Measured {who} residual SD $\hat\sigma_{{{sym}}}$ [{unit}]", title, f"p13_{t}_{'ff' if who == 'FastFit' else 'net'}.png")
        ffv = {(r["group"], r["eta"]): r for r in ff_rows}
        worse = [dict(pt=PT_EDGES[a["group"]], eta=a["eta"], n=a["n"], ff=a["value"], net=b["value"]) for b in nn_rows
                 for a in [ffv[(b["group"], b["eta"])]] if b["value"] >= a["value"]]
        NUM["bins"][t] = dict(total=len(nn_rows), better=len(nn_rows) - len(worse), worse=worse)
        if t == "pt":  # 1σ resolution in GeV per pT bucket, and the median error above |eta| 2 (3-seed mean prediction)
            NUM["pt_gev_by_pt"] = []
            for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
                k = (d["pt"] >= lo) & (d["pt"] < hi)
                f = k & (d["eta"] > 2)
                NUM["pt_gev_by_pt"].append(dict(lo=lo, hi=hi, n=int(k.sum()), ff=s68(ef[k]), net=s68(en[k]),
                                                ff_median_fwd=float(np.median(ef[f])) if f.sum() > 20 else None,
                                                net_median_fwd=float(np.median(en[f])) if f.sum() > 20 else None))


TGT = (("d0", "d0", "µm"), ("z0", "z0", "µm"), ("phi", "φ", "mrad"), ("pt", "pT", "%"), ("eta", "η", "×10⁻⁴"))
T_COL = dict(d0="#0072B2", z0="#E69F00", phi="#009E73", pt="#CC79A7", eta="#D55E00")


def part5():
    """bigger nets, more data, BDTs (fpga-config/scaling.py -> tables/scaling.json)"""
    J = json.loads((FC / "tables" / "scaling.json").read_text())
    S, NN = J["summary"], J["nn"]
    sizes = ("4x4", "8x8", "16x16", "32x32", "64x64", "128x128")
    NUM["scaling"] = {t: {k: S[t][k] for k in ("fastfit", "chosen", "best_any", "bdt_cheap", "bdt_best")} for t, _, _ in TGT}
    NUM["scaling_total_bdt_luts"] = S["bdt_cheap_total_luts"]
    plt.rcParams.update({"font.size": 13})

    # 15. each chosen net made bigger: improvement of the 1σ resolution over the chosen size (NUM keeps the change, new/chosen - 1)
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained")
    curves = {}
    for a, q, lab in zip(ax, ("core", "core_barrel"), (r"all $|\eta|$", r"barrel $|\eta|<0.9$")):
        for t, name, _ in TGT:
            size0, st = S[t]["chosen"]["key"]
            ref = S[t]["chosen"][q]
            pts = [(NN[f"{t}|{z}|{st}"]["dsp"], 100 * (NN[f"{t}|{z}|{st}"][q] / ref - 1), z) for z in sizes[sizes.index(size0):]
                   if f"{t}|{z}|{st}" in NN]  # the chosen net and every bigger one
            curves[(t, q)] = pts
            a.plot([x for x, _, _ in pts], [-y for _, y, _ in pts], "o-", color=T_COL[t], lw=2, ms=6, label=name)
            x0 = next(x for x, _, z in pts if z == size0)
            a.plot(x0, 0, "*", color=T_COL[t], ms=17, mec="k", mew=0.8, zorder=5)
        a.axhline(0, color="k", lw=1)
        a.axvline(2000, color="#D55E00", ls=":", lw=1.5)
        a.text(2100, -12.5, "~2k-DSP\nbudget", color="#D55E00", fontsize=11, va="bottom")
        a.set(xscale="log", xlim=(20, 6000), ylim=(-13, 6), xlabel="DSPs per net (VU13P: 12,288)", ylabel="1σ resolution improvement\nover the chosen net [%]")
        a.set_title(lab, fontsize=14)
        style(a, "both")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=5, fontsize=12, loc="outside upper center")
    save(fig, "p15_size.png")
    NUM["size_curves"] = {f"{t}|{q}": v for (t, q), v in curves.items()}

    # 16. learning curve: the chosen inputs at 16x16 and 64x64, trained on 25 / 50 / 100% of the training tracks
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained", sharey=True)
    lc = {}
    for a, z in zip(ax, ("16x16", "64x64")):
        for t, name, _ in TGT:
            L = S[t]["learning"][z]
            y = [100 * (L[f]["core"] / L["1"]["core"] - 1) for f in ("0.25", "0.5", "1")]
            lc[f"{t}|{z}"] = y
            a.plot([0, 1, 2], [-v for v in y], "o-", color=T_COL[t], lw=2, ms=6, label=name)  # equal steps: each one doubles the data; plotted as improvement
        a.axhline(0, color="k", lw=1)
        a.set(xticks=[0, 1, 2], xlim=(-0.25, 2.25), ylim=(-6, 2), xlabel="training tracks used (100% = 43.7k tracks)")
        a.set_xticklabels(["25%", "50%", "100%"])
        a.set_title(f"{z.replace('x', '×')} nets, chosen inputs", fontsize=14)
        style(a, "both")
    ax[0].set_ylabel("1σ resolution improvement\nover 100% of the data [%]")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=5, fontsize=12, loc="outside upper center")
    save(fig, "p16_data.png")
    NUM["learning"] = lc

    # 17. BDTs vs the chosen nets: improvement of the 1σ resolution over FastFit
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained")
    kinds = (("chosen", "chosen net (DSPs)", C["hits"]), ("bdt_cheap", "BDT, same share of the chip (LUTs)", C["inner"]),
             ("bdt_best", "best BDT in the sweep", "#E7B8D3"))
    for a, q, lab in zip(ax, ("core", "core_barrel"), (r"all $|\eta|$", r"barrel $|\eta|<0.9$")):
        x = np.arange(len(TGT))
        for j, (k, klab, col) in enumerate(kinds):
            v = [100 * (1 - S[t][k][q] / S[t]["fastfit"][q]) for t, _, _ in TGT]
            a.bar(x + (j - 1) * 0.27, v, 0.25, color=col, label=klab)
            for xi, vi in zip(x + (j - 1) * 0.27, v):
                a.text(xi, vi + 1, f"{vi:.0f}", ha="center", va="bottom", fontsize=10.5)
        a.axhline(0, color="k", lw=1)
        a.set_xticks(x, [n for _, n, _ in TGT])
        a.set(ylim=(-4, 56), ylabel="1σ resolution improvement\nover FastFit [%]")
        a.set_title(lab, fontsize=14)
        style(a)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, fontsize=12, loc="outside upper center")
    save(fig, "p17_bdt.png")


def part6():
    """what the 1σ resolution is: FastFit's d0 residuals on the displaced test tracks, central 68% band and the tails"""
    d = np.load(FC / "data" / "test_disp.npz")
    e = 1e4 * (d["X"][:, 3] - d["d0"])  # FastFit d0 - true d0 [um]
    q16, q50, q84 = np.percentile(e, [15.87, 50, 84.13])
    core, rms = (q84 - q16) / 2, float(np.sqrt(np.mean(e ** 2)))
    tail = float(np.mean(np.abs(e - q50) > 3 * core))
    assert abs(core - s68(e)) < 1e-9
    NUM["core_width_demo"] = dict(q16=float(q16), q84=float(q84), median=float(q50), core=float(core), rms=rms, tail_3core=tail,
                                  inside=float(np.mean((e >= q16) & (e <= q84))), n=int(len(e)))
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained")
    a = ax[0]
    a.hist(e, bins=np.arange(-250, 251, 5), color=C["ff"])
    a.axvspan(q16, q84, color=C["hits"], alpha=0.15, lw=0)
    minus = lambda v: f"{v:+.1f}".replace("-", "−")
    for q, lab, ha in ((q16, f"16th percentile\n{minus(q16)} µm", "right"), (q84, f"84th percentile\n{minus(q84)} µm", "left")):
        a.axvline(q, color=C["hits"], lw=2)
        a.text(q + (-6 if ha == "right" else 6), 0.97 * a.get_ylim()[1], lab, ha=ha, va="top", fontsize=11.5, color=C["hits"])
    y = 0.42 * a.get_ylim()[1]
    a.annotate("", (q16, y), (q84, y), arrowprops=dict(arrowstyle="<->", color="k", lw=1.5))
    a.text(q84 + 12, y, "central 68%\nof tracks", ha="left", va="center", fontsize=12)
    a.text(q84 + 12, 0.68 * a.get_ylim()[1], f"1σ resolution = half\nthe band = {core:.1f} µm", ha="left", va="center", fontsize=12.5,
           fontweight="bold")
    a.set(xlim=(-250, 250), xlabel="FastFit d0 − true d0 [µm]", ylabel="tracks per 5 µm")
    a.set_title("linear scale, ±250 µm", fontsize=14)
    style(a)
    a = ax[1]
    a.hist(e, bins=np.arange(-2000, 2001, 20), color=C["ff"])
    a.set_yscale("log")
    a.axvspan(q16, q84, color=C["hits"], alpha=0.15, lw=0)
    for x in (-rms, rms):
        a.axvline(x, color=C["prompt"], ls=":", lw=2)
    a.text(rms + 40, 0.5 * a.get_ylim()[1], f"± RMS\n= {rms:.0f} µm", color=C["prompt"], fontsize=12, va="top")
    a.text(-1950, 0.5 * a.get_ylim()[1], f"{100 * tail:.0f}% of tracks lie\nbeyond ±3σ:\nthey set the RMS,\nnot the 1σ resolution",
           fontsize=11.5, va="top")
    a.set(xlim=(-2000, 2000), xticks=[-2000, -1000, 0, 1000, 2000], xlabel="FastFit d0 − true d0 [µm]", ylabel="tracks per 20 µm (log)")
    a.set_title("log scale, ±2 mm: the tails", fontsize=14)
    style(a)
    save(fig, "p00_core_width.png")


def part7():
    """much larger BDTs (fpga-config/bdt.py --big -> tables/bdt_big_<param>.json): improvement of the 1σ resolution over the chosen net vs the
    estimated LUTs on the actual splits; each line joins the BDTs that beat every cheaper one on the holdout, shown on the test"""
    S = json.loads((FC / "tables" / "scaling.json").read_text())["summary"]
    tag = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
    share = lambda r: 100 * r["luts_nodes"] / 1_728_000
    out = {}
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.3), layout="constrained")
    for t, name, _ in TGT:
        rows = json.loads((FC / "tables" / f"bdt_big_{t}.json").read_text())
        ch, bn = S[t]["chosen"], S[t]["best_any"]
        rel = lambda v, q: 100 * (v[q] / ch[q] - 1)
        by = {}  # per (depth, trees) the learning rate with the best holdout core width, as in scaling.py
        for r in rows:
            k = (r["depth"], r["trees"])
            if k not in by or r["hold_fixed"]["core"] < by[k]["hold_fixed"]["core"]:
                by[k] = r
        front, h = [], np.inf
        for r in sorted(by.values(), key=share):
            if r["hold_fixed"]["core"] < h:
                front.append(r)
                h = r["hold_fixed"]["core"]
        best = min(rows, key=lambda r: r["hold_fixed"]["core"])
        assert front[-1] is best, "the holdout-best BDT must end its front"
        pick = lambda r: dict(depth=r["depth"], lr=r["lr"], trees=r["trees"], share=share(r),
                              **{q: rel(r[f"{tag[t]}_fixed"], q) for q in ("core", "core_barrel")})
        out[t] = dict(best=pick(best), cap5=pick(min((r for r in rows if share(r) <= 5), key=lambda r: r["hold_fixed"]["core"])),
                      best_net=dict(key=bn["key"], share=100 * bn["dsp"] / 12_288, **{q: rel(bn, q) for q in ("core", "core_barrel")}))
        for a, q in zip(ax, ("core", "core_barrel")):
            a.plot([share(r) for r in front], [-rel(r[f"{tag[t]}_fixed"], q) for r in front], "-o", color=T_COL[t], ms=4.5, lw=1.8, label=name)
            x, v = out[t]["best_net"]["share"], -out[t]["best_net"][q]  # plotted as improvement
            a.plot(x, max(v, -3.6), "o", ms=10, mfc="none", mew=1.8, color=T_COL[t])
            if v < -3.6:  # z0's 32x32 in the barrel: drawn at the bottom edge, labelled with its value
                a.annotate(f"{v:+.0f}%".replace("-", "−"), (x, -3.6), xytext=(9, 0), textcoords="offset points", va="center", fontsize=11, color=T_COL[t])
    out["total_best_share"] = sum(out[t]["best"]["share"] for t, _, _ in TGT)
    out["total_cap5_share"] = sum(out[t]["cap5"]["share"] for t, _, _ in TGT)
    NUM["bdt_large"] = out
    ax[0].plot([], [], "o", ms=10, mfc="none", mew=1.8, color="0.35", label="best net, any size")
    for a, lab in zip(ax, (r"all $|\eta|$", r"barrel $|\eta|<0.9$")):
        a.axhspan(-1, 1, color="0.92", zorder=0)
        a.text(190, 0.95, "±1%: seed spread of the nets", ha="right", va="top", fontsize=10, color="0.45")
        a.axhline(0, color="k", lw=1)
        a.axvline(100, color="0.4", ls=":", lw=1.2)
        a.text(95, -3.8, "whole chip", ha="right", va="bottom", fontsize=11, color="0.35")
        a.set(xscale="log", xlim=(0.4, 200), ylim=(-4, 6), ylabel="1σ resolution improvement\nover the chosen net [%]",
              xlabel="share of the VU13P [%] (BDTs: LUTs; nets: DSPs)")
        a.set_title(lab, fontsize=14)
        style(a, "both")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=6, fontsize=12, loc="outside upper center")
    save(fig, "p18_bdt_large.png")


def part8():
    """after slide 11: predicted vs true and the full error distribution, d0 (256x128, hits-signal) and z0 (128x128, the largest
    z0 net; no 256x128 was trained for z0), both on FastFit + hit offsets, float, 3-seed mean prediction"""
    from matplotlib.colors import LogNorm
    plt.rcParams.update({"font.size": 12})
    Td, Tr, Tp = hs_test("disp"), hs_test("prompt"), fc_test("prompt")
    D = runs(lambda lr, sd: HS / "runs" / f"disp_ff_local_lr{lr}_seed{sd}")
    d0, d0r = (np.mean([r[1][f"{tag}_pred_um"] for r in D], 0) for tag in ("disp", "prompt"))
    z0 = Tp["ff_z0"] + np.mean([r[1]["prompt_float_pred_um"] for r in
                                runs(lambda lr, sd: FC / "runs" / "128x128" / f"z0_ff_local_cl_lr{lr}_seed{sd}")], 0)
    (fc, axc), (fe, axe) = (plt.subplots(1, 2, figsize=(11.4, 4.7), layout="constrained") for _ in range(2))
    NUM["dist"] = {}
    # correlation on the real (prompt) tracks: d0 (net trained on flat +-2 mm) x +-40 um, y +-300 um; error on the samples scored elsewhere
    for i, (t, net, sample, p, ff, true, ct, cp, scale, unit, xlim, ylim, elim) in enumerate((
            ("d0", "256×128", "displaced", d0, Td["ff"], Td["true"], Tr["true"], d0r, 1, r"$\mu$m", 40, 300, 600),
            ("z0", "128×128", "prompt", z0, Tp["ff_z0"], Tp["z0"], Tp["z0"], z0, 1e-3, "mm", 165, 165, 1500))):
        cut = 3 * s68(ff - true)
        st = {k: dict(core=s68(x - true), tail=float(np.mean(np.abs(x - true) > cut)), median=float(np.median(x - true)))
              for k, x in (("ff", ff), ("nn", p))}
        NUM["dist"][t] = dict(st, slope=slope(p, true), cut=cut, net=net, real=dict(slope=slope(cp, ct), true_sd=float(np.std(ct)),
                                                                                    core=s68(cp - ct), pred_sd=float(np.std(cp))))
        a = axc[i]
        a.hist2d(scale * ct, scale * cp, bins=(80, 150), range=[[-xlim, xlim], [-ylim, ylim]], norm=LogNorm(), cmap="Blues", rasterized=True)
        a.plot([-xlim, xlim], [-xlim, xlim], "k--", lw=0.8)
        a.xaxis.set_major_locator(plt.MaxNLocator(5))
        a.set(xlabel=rf"true ${t[0]}_0$ [{unit}]", ylabel=rf"predicted ${t[0]}_0$ [{unit}]")
        a.set_title(f"${t[0]}_0$, {net} net, real test tracks: slope {slope(cp, ct):.2f}", fontsize=13)
        a.grid(alpha=0.25)
        a = axe[i]
        bins = np.linspace(-elim, elim, 121)
        a.hist(ff - true, bins, histtype="stepfilled", color=C["ff"], alpha=0.6,
               label=f"FastFit: 1σ resolution {st['ff']['core']:.1f} µm, tails {100 * st['ff']['tail']:.1f}%")
        a.hist(p - true, bins, histtype="step", color=C["hits"], lw=1.8,
               label=f"{net} net: 1σ resolution {st['nn']['core']:.1f} µm, tails {100 * st['nn']['tail']:.1f}%")
        for x in (-cut, cut):
            a.axvline(x, color="0.4", ls=":", lw=1)
        a.set(yscale="log", xlim=(-elim, elim), ylim=(0.7, 40 * a.get_ylim()[1]), xlabel=rf"${t[0]}_0$ error, predicted − true [$\mu$m]", ylabel="tracks")
        a.set_title(f"${t[0]}_0$ error, {sample} test tracks", fontsize=13)
        a.legend(frameon=False, fontsize=11.5, loc="upper left")
        style(a)
    save(fc, "p11b_corr.png")
    save(fe, "p11c_err.png")


def corr_by_pt(true, pred, ff, pt, lim, label, xlabel, ylabel, name, ticks=None, beyond="the axes", share=True, colors=None, hl="#D55E00"):
    """predicted against true per true-pT group: 2D histograms (log colour), equal axes, so a parameter measured better than its spread
    lies on the diagonal. lim(k) -> axis range for tracks k; label(stats) -> box text; colors: one per pT group (default Blues);
    hl: box-text colour where the 1σ resolution is below the true spread. Returns the per-group stats."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
    fig, ax = plt.subplots(1, 5, figsize=(13, 3.3), layout="constrained", sharey=share)
    out = []
    for g, (a, lo, hi) in enumerate(zip(ax, PT_EDGES[:-1], PT_EDGES[1:])):
        k = (pt >= lo) & (pt < hi)
        r = lim(k)
        st = dict(lo=lo, hi=hi, n=int(k.sum()), true_sd=float(np.std(true[k])), core=s68(pred[k] - true[k]), ff_core=s68(ff[k] - true[k]),
                  slope=slope(pred[k], true[k]), outside=float(np.mean((pred[k] < r[0]) | (pred[k] > r[1]))))
        out.append(st)
        c = None if colors is None else np.array(to_rgb(colors[g]))
        cmap = "Blues" if c is None else LinearSegmentedColormap.from_list(f"pt{g}", [0.8 + 0.2 * c, c, 0.55 * c])
        a.hist2d(true[k], pred[k], bins=40, range=[r, r], norm=LogNorm(), cmap=cmap, rasterized=True)
        a.plot(r, r, "k--", lw=0.8)
        a.set_title(rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T$ {lo:g}–{hi:g} GeV", fontsize=13, **({} if c is None else dict(color=c)))
        box = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5)
        a.text(0.04, 0.96, label(st), transform=a.transAxes,
               va="top", fontsize=11, color=hl if hl and st["core"] < st["true_sd"] else "0.2", bbox=box)
        a.text(0.96, 0.04, f"{st['n']:,} tracks" + (f"\n{100 * st['outside']:.0f}% beyond {beyond}" if st["outside"] > 0.01 else ""),
               transform=a.transAxes, ha="right", fontsize=10, color="0.35", bbox=box)
        a.set(xlabel=xlabel, aspect="equal")
        if ticks:
            a.set_xticks(ticks)
        a.grid(alpha=0.25)
    ax[0].set_ylabel(ylabel)
    save(fig, name)
    return out


def part9():
    """the d0 panel of p11b_corr split by true pT: same net and tracks, equal axes so a resolved d0 shows as the diagonal"""
    plt.rcParams.update({"font.size": 12})
    Tr, L = hs_test("prompt"), 40
    p = np.mean([r[1]["prompt_pred_um"] for r in runs(lambda lr, sd: HS / "runs" / f"disp_ff_local_lr{lr}_seed{sd}")], 0)
    NUM["d0_real_by_pt"] = corr_by_pt(Tr["true"], p, Tr["ff"], Tr["pt"], lambda k: (-L, L),
                                      lambda st: f"1σ resolution {st['core']:.0f} µm\ntrue d0 spread {st['true_sd']:.0f} µm",
                                      r"true $d_0$ [$\mu$m]", r"predicted $d_0$ [$\mu$m]", "p11d_corr_pt.png", ticks=(-20, 0, 20), beyond=f"±{L} µm")


def part10():
    """after each per-bin resolution slide: predicted against true per pT group for the chosen FPGA net (fixed point, 3-seed mean
    prediction) on the real (prompt) test tracks, one colour per pT group as in the resolution plots. phi is in the frame the nets
    use (innermost hit at phi = 0); pT = FastFit pT corrected by the net."""
    plt.rcParams.update({"font.size": 12})
    T = fc_test("prompt")
    X, pt = T["X"], T["pt"]
    net = lambda size, t, s: np.mean([r[1]["prompt_fixq_pred_um"] for r in runs(lambda lr, sd: FC / "runs" / size / f"{t}_{s}_lr{lr}_seed{sd}")], 0)
    sym = lambda v: lambda k: (-float(np.percentile(np.abs(v[k]), 99.5)), float(np.percentile(np.abs(v[k]), 99.5)))  # per pT group
    sig = lambda v: f"{v:.{max(1 - int(np.floor(np.log10(abs(v)))), 0)}f}"  # 2 significant digits, trailing zeros kept
    ff_pt = pt * np.abs(T["c_t"] / X[:, 0])  # FastFit pT (pT is 1 / |curvature|)
    phi_t, eta_t = 1e3 * T["phi_t"], T["eta_t"]
    NUM["corr_by_pt"] = {}
    for t, true, pred, ff, lim, unit, label, kw in (
            ("d0", T["d0"], net("16x16", "d0", "ff_cl"), T["ff_d0"], lambda k: (-40, 40), r"$d_0$ [$\mu$m]",
             lambda st: f"1σ resolution {st['core']:.0f} µm\ntrue d0 spread {st['true_sd']:.0f} µm", dict(ticks=(-20, 0, 20), beyond="±40 µm")),
            ("z0", T["z0"] / 1e3, (T["ff_z0"] + net("8x8", "z0", "ff_cl")) / 1e3, T["ff_z0"] / 1e3, lambda k: (-120, 120), r"$z_0$ [mm]",
             lambda st: f"1σ resolution {1e3 * st['core']:.0f} µm\ntrue z0 spread {st['true_sd']:.0f} mm", dict(ticks=(-100, 0, 100))),
            ("phi", phi_t, 1e3 * X[:, 2] + 1e-3 * net("8x8", "phi", "ff_cl"), 1e3 * X[:, 2], sym(phi_t), r"$\phi$ [mrad]",
             lambda st: f"1σ resolution {sig(st['core'])} mrad\ntrue φ spread {sig(st['true_sd'])} mrad", dict(share=False)),
            ("eta", eta_t, X[:, 1] + 1e-4 * net("8x8", "eta", "ff_cl"), X[:, 1], sym(eta_t), r"$\eta$",
             lambda st: f"1σ resolution {sig(1e4 * st['core'])}×10⁻⁴\ntrue η spread {sig(st['true_sd'])}", dict(share=False)),
            ("pt", pt, ff_pt / (1 + net("8x8", "pt", "ff_local") / 100), ff_pt,
             lambda k: (float(np.floor(pt[k].min())), float(np.ceil(np.percentile(pt[k], 99.5)))), r"$p_T$ [GeV]",
             lambda st: f"1σ resolution {sig(st['core'])} GeV\ntrue pT spread {sig(st['true_sd'])} GeV", dict(share=False))):
        NUM["corr_by_pt"][t] = corr_by_pt(true, pred, ff, pt, lim, label, f"true {unit}", f"predicted {unit}", f"p14_corr_{t}.png",
                                          colors=COLORS, hl=None, **kw)


def main():
    PLOTS.mkdir(exist_ok=True)
    D, Td, _ = part1()
    part2(D, Td)
    part3()
    part4()
    part5()
    part6()
    part7()
    part8()
    part9()
    part10()
    (PLOTS / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(json.dumps({k: v for k, v in NUM.items() if k not in ("fc",)}, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
