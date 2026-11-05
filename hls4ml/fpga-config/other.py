"""phi, pT, eta nets (train.py targets, truth from truth.py): scan tables and checks that the chosen nets really measure.
Per (target, inputs, size) the learning rate with the best mean holdout NLL; 3-seed mean (+- sd); fixed point ('fixq').
Baselines with no net (0 DSP, lookup tables of the median correction): 'eta table' per FastFit |eta| bin (holdout tracks, as in
the deck) and 'full table' per (charge, signed FastFit eta, FastFit |c| quartile), 208 cells from the training tracks: the best
a table without hits can do. Checks of the chosen nets, on the untouched prompt tracks and on the displaced ones:
  - calibration: slope of the median true correction vs the predicted one in deciles of the prediction (1 = right size)
  - 1σ resolution per |eta|, pT and |d0| bin vs FastFit and the tables; 95% half-width (tails); bias per |eta| bin
  - predicted sigma: fraction of tracks within 1 and 2 sigma (68%, 95% if calibrated)
  - charge: tracks whose FastFit curvature has the wrong sign (the pT target uses |c_true / c_FastFit|)
Writes tables/other.json, tables/{scan_other,other_res,other_checks,other_by_pt}.tex, plots/other_vs_eta.{pdf,png}.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/other.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import LRS, SEEDS, SETS, target  # noqa: E402

OTHER = ("phi", "pt", "eta")
O_SETS = ("ff", "ff_cl", "ff_local", "ff_local_cl")
SIZES = ("8x8", "16x16", "32x32", "64x64", "128x128")
CHOICE = dict(phi=("ff_cl", "8x8"), pt=("ff_local", "8x8"), eta=("ff_cl", "8x8"))
NAME = dict(phi=r"$\phi$ [mrad]", pt=r"$p_T$ [%]", eta=r"$\eta$ [$10^{-4}$]")
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
ETA_EDGES = np.round(np.arange(0, 2.61, 0.2), 2)
D0_EDGES = (0, 500, 1000, 1500, 2001)  # um
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
s95 = lambda e: float(np.diff(np.percentile(e, [2.275, 97.725]))[0] / 2)
tex = lambda t: NAME[t].replace("%", "\\%")  # for the LaTeX tables
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def err(t, d, p):
    """error of FastFit + correction p: phi [mrad], pT_pred / pT_true - 1 [%], eta [1e-4]"""
    y = target(d, t)
    return 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)


def calib(p, y):
    """slope of the median true correction vs the median predicted one in the central 8 deciles of the prediction (1 = right
    size). Robust to the tails, unlike a least-squares slope; no cut on y (that biases it low); the outer deciles are skewed and
    bias it high (synthetic check in main)."""
    k = np.clip(np.digitize(p, np.percentile(p, np.linspace(0, 100, 11))) - 1, 0, 9)
    return float(np.polyfit([np.median(p[k == i]) for i in range(1, 9)], [np.median(y[k == i]) for i in range(1, 9)], 1)[0])


def met(e, d):
    b = d["eta"] < 0.9
    return dict(core=s68(e), core_barrel=s68(e[b]), core_endcap=s68(e[~b]), bias=float(np.median(e)), s95=s95(e))


def runs(size, t, s):
    """the 3 seeds at the learning rate with the best mean holdout NLL: [(meta, npz)], or None if not trained"""
    f = lambda lr, sd, ext: HERE / "runs" / size / f"{t}_{s}_lr{lr:g}_seed{sd}.{ext}"  # (with_suffix would eat the '.003')
    if not f(LRS[0], SEEDS[0], "json").exists():
        return None
    hold = {lr: np.mean([json.loads(f(lr, sd, "json").read_text())["best_hold_nll"] for sd in SEEDS]) for lr in LRS}
    lr = min(hold, key=hold.get)
    return [(json.loads(f(lr, sd, "json").read_text()), np.load(f(lr, sd, "npz"))) for sd in SEEDS]


def tables(tr, ho):
    """0-DSP lookup tables of the median correction: (eta table, full table) -> functions of a dataset"""
    e1 = np.r_[ETA_EDGES, np.inf]  # as in the deck (hits-deck/make_plots.py)
    cell1 = lambda d: np.clip(np.digitize(np.abs(d["X"][:, 1]), e1) - 1, 0, len(e1) - 2)
    qc = np.percentile(np.abs(tr["X"][:, 0]), [25, 50, 75])
    e3 = np.round(np.arange(-2.6, 2.61, 0.2), 2)
    cell3 = lambda d: ((d["X"][:, 0] > 0) * 26 + np.clip(np.digitize(d["X"][:, 1], e3) - 1, 0, 25)) * 4 + np.digitize(np.abs(d["X"][:, 0]), qc)
    out = {}
    for t in OTHER:
        y1, c1 = target(ho, t), cell1(ho)
        m1 = np.array([np.median(y1[c1 == k]) if (c1 == k).sum() > 20 else 0.0 for k in range(len(e1) - 1)])
        y3, c3 = target(tr, t), cell3(tr)
        m3 = np.array([np.median(y3[c3 == k]) if (c3 == k).sum() > 200 else 0.0 for k in range(208)])
        out[t] = (lambda d, m1=m1: m1[cell1(d)], lambda d, m3=m3: m3[cell3(d)])
    return out


def main():
    g = np.random.default_rng(0)
    x = g.standard_t(3, 200_000)
    assert abs(calib(x, 0.7 * x + 2 * g.standard_t(2, 200_000)) - 0.7) < 0.03  # heavy tails on both sides
    T = {tag: dict(np.load(HERE / "data" / f"test_{tag}.npz")) for tag in ("prompt", "disp")}
    ho = dict(np.load(HERE / "data" / "hold_disp.npz"))
    tr = dict(np.load(HERE / "data" / "train_disp.npz"))
    LUT = tables(tr, ho)
    del tr
    R = dict(flips={tag: float(np.mean(np.sign(d["c_t"]) != np.sign(d["X"][:, 0]))) for tag, d in T.items()})
    print("charge flips", R["flips"])
    scan, chk, curves = {}, {}, {}
    for t in OTHER:
        base = {"FastFit": {tag: np.zeros(len(d["d0"])) for tag, d in T.items()},
                "eta table": {tag: LUT[t][0](d) for tag, d in T.items()}, "full table": {tag: LUT[t][1](d) for tag, d in T.items()}}
        R[t] = {k: {tag: met(err(t, T[tag], p[tag]), T[tag]) for tag in T} for k, p in base.items()}
        for size in SIZES:
            for s in O_SETS:
                rs = runs(size, t, s)
                if rs is None:
                    continue
                m = {tag: [met(err(t, T[tag], r[f"{tag}_fixq_pred_um"]), T[tag]) for _, r in rs] for tag in T}
                scan[(t, size, s)] = dict(dsp=rs[0][0]["dsp"], n_in=rs[0][0]["n_in"], lr=rs[0][0]["lr"],
                                          **{tag: {q: (float(np.mean([x[q] for x in v])), float(np.std([x[q] for x in v]))) for q in v[0]}
                                             for tag, v in m.items()})
        # checks of the chosen net (and the same-size net without hits)
        s, size = CHOICE[t]
        rs, rs_ff = runs(size, t, s), runs(size, t, "ff")
        c = {}
        for tag, d in T.items():
            y, b = target(d, t), d["eta"] < 0.9
            per = []
            for _, r in rs:
                p, sg = r[f"{tag}_fixq_pred_um"], r[f"{tag}_fixq_sigma_um"]
                per.append(dict(slope=calib(p, y), slope_barrel=calib(p[b], y[b]), cover1=float(np.mean(np.abs(p - y) < sg)),
                                cover2=float(np.mean(np.abs(p - y) < 2 * sg))))
            c[tag] = {q: (float(np.mean([x[q] for x in per])), float(np.std([x[q] for x in per]))) for q in per[0]}
            preds = {"FastFit": base["FastFit"][tag], "eta table": base["eta table"][tag], "full table": base["full table"][tag]}
            preds |= {"net without hits": [r[f"{tag}_fixq_pred_um"] for _, r in rs_ff], "chosen net": [r[f"{tag}_fixq_pred_um"] for _, r in rs]}
            bins = dict(eta=[(d["eta"] >= lo) & (d["eta"] < hi) for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:])],
                        pt=[(d["pt"] >= lo) & (d["pt"] < hi) for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:])],
                        d0=[(np.abs(1e4 * d["d0"]) >= lo) & (np.abs(1e4 * d["d0"]) < hi) for lo, hi in zip(D0_EDGES[:-1], D0_EDGES[1:])])
            if tag == "prompt":
                del bins["d0"]  # prompt d0 is ~10 um
            for k, p in preds.items():
                ps = p if isinstance(p, list) else [p]
                for bn, masks in bins.items():
                    curves[(t, tag, k, bn)] = [float(np.mean([s68(err(t, d, pp)[m]) for pp in ps])) for m in masks]
                curves[(t, tag, k, "bias_eta")] = [float(np.mean([np.median(err(t, d, pp)[m]) for pp in ps])) for m in bins["eta"]]
            net, ff = np.array(curves[(t, tag, "chosen net", "eta")]), np.array(curves[(t, tag, "FastFit", "eta")])
            c[tag]["eta_bins_better"] = (int(np.sum(net < ff)), len(ff))
            c[tag]["eta_bins_better_than_full_table"] = (int(np.sum(net < np.array(curves[(t, tag, "full table", "eta")]))), len(ff))
            c[tag]["pt_bins_better"] = (int(np.sum(np.array(curves[(t, tag, "chosen net", "pt")]) < np.array(curves[(t, tag, "FastFit", "pt")]))),
                                        len(PT_EDGES) - 1)
            c[tag]["max_bias_over_core"] = float(np.max(np.abs(curves[(t, tag, "chosen net", "bias_eta")]) / net))
            c[tag]["max_bias_over_core_fastfit"] = float(np.max(np.abs(curves[(t, tag, "FastFit", "bias_eta")]) / ff))
            c[tag]["s95"] = {k: float(np.mean([met(err(t, d, pp), d)["s95"] for pp in (p if isinstance(p, list) else [p])])) for k, p in preds.items()}
        chk[t] = c
        print(t, "baselines (disp core/barrel):", {k: f"{v['disp']['core']:.4g}/{v['disp']['core_barrel']:.4g}" for k, v in R[t].items()})
        print(t, "checks:", json.dumps(c))

    R["scan"] = {"|".join(k): v for k, v in scan.items()}
    R["checks"], R["curves"] = chk, {"|".join(k): v for k, v in curves.items()}
    (HERE / "tables" / "other.json").write_text(json.dumps(R, indent=1))

    # scan table: rows (inputs, size), columns phi / pT / eta core (barrel), displaced test, fixed point
    nice = {"ff": "FastFit only", "ff_cl": "+ inner-hit fits", "ff_local": "+ all offsets", "ff_local_cl": "+ offsets + inner fits"}
    lines = []
    for s in O_SETS:
        sizes = [z for z in SIZES if ("phi", z, s) in scan]
        for size in sizes:
            r0 = scan[("phi", size, s)]
            cells = []
            for t in OTHER:
                v = scan.get((t, size, s))
                cells.append(f"{v['disp']['core'][0]:.3g}$\\pm${v['disp']['core'][1]:.1g} & {v['disp']['core_barrel'][0]:.3g}" if v else "-- & --")
            lines.append(f"{nice[s] if size == sizes[0] else ''} & {size.replace('x', '$\\times$')} & {r0['n_in']} & {r0['dsp']:,} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    for k in ("FastFit", "eta table", "full table"):
        lines.append(f"{k if k == 'FastFit' else k + ' (no net)'} & -- & -- & 0 & "
                     + " & ".join(f"{R[t][k]['disp']['core']:.3g} & {R[t][k]['disp']['core_barrel']:.3g}" for t in OTHER) + r" \\")
    (HERE / "tables" / "scan_other.tex").write_text("\n".join(lines) + "\n")

    # resolution vs every baseline (displaced test; the chosen net also on the untouched prompt tracks), and the checks
    sig = lambda x: f"{x:.3g}" if abs(x) >= 100 else f"{x:#.3g}"  # 3 significant digits, keeping trailing zeros (2.00)
    cell = lambda m: f"{sig(m['core'])} ({sig(m['core_barrel'])})"
    lines = []
    for t in OTHER:
        s_, z_ = CHOICE[t]
        ch, nh = scan[(t, z_, s_)], scan[(t, z_, "ff")]
        mean = lambda v, tag: {q: v[tag][q][0] for q in ("core", "core_barrel")}
        lines.append(f"{tex(t)} & " + " & ".join(cell(R[t][k]["disp"]) for k in ("FastFit", "eta table", "full table"))
                     + f" & {cell(mean(nh, 'disp'))} & {cell(mean(ch, 'disp'))} & {cell(mean(ch, 'prompt'))} \\\\")
    (HERE / "tables" / "other_res.tex").write_text("\n".join(lines) + "\n")
    rng = lambda v: f"{min(v):.3g}--{max(v):.3g}"
    c, cu = chk, lambda t, k: curves[(t, "disp", k, "d0")]
    rows = {"calibration slope, all / barrel": lambda t: f"{c[t]['disp']['slope'][0]:.2f} / {c[t]['disp']['slope_barrel'][0]:.2f}",
            "tracks within 1 / 2 predicted $\\sigma$ (ideal 68 / 95\\%)": lambda t: f"{100 * c[t]['disp']['cover1'][0]:.0f} / {100 * c[t]['disp']['cover2'][0]:.0f}\\%",
            "$|\\eta|$ bins better than FastFit, prompt / displaced": lambda t: f"{c[t]['prompt']['eta_bins_better'][0]} / {c[t]['disp']['eta_bins_better'][0]} of 13",
            "$p_T$ bins better than FastFit": lambda t: f"{c[t]['disp']['pt_bins_better'][0]} of 5",
            "$1\\sigma$ resolution over $|d_0|$ bins: net (FastFit)": lambda t: f"{rng(cu(t, 'chosen net'))} ({rng(cu(t, 'FastFit'))})",
            "95\\% half-width: FastFit $\\to$ net": lambda t: f"{c[t]['disp']['s95']['FastFit']:.3g} $\\to$ {c[t]['disp']['s95']['chosen net']:.3g}",
            "largest $|$median$|$ / $1\\sigma$ resolution in an $|\\eta|$ bin: FastFit $\\to$ net": lambda t: f"{c[t]['disp']['max_bias_over_core_fastfit']:.2f} $\\to$ {c[t]['disp']['max_bias_over_core']:.2f}"}
    lines = [f"{k} & " + " & ".join(f(t) for t in OTHER) + " \\\\" for k, f in rows.items()]
    (HERE / "tables" / "other_checks.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for i, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        lab = f"$\\geq${lo}" if np.isinf(hi) else f"{lo}--{hi}"
        lines.append(lab + " & " + " & ".join(f"{curves[(t, 'disp', k, 'pt')][i]:.3g}" for t in OTHER for k in ("FastFit", "full table", "chosen net")) + r" \\")
    (HERE / "tables" / "other_by_pt.tex").write_text("\n".join(lines) + "\n")

    # core width vs |eta|: FastFit, tables, net without hits, chosen net; prompt (solid) and displaced (open) tests
    mid = (ETA_EDGES[:-1] + ETA_EDGES[1:]) / 2
    sty = {"FastFit": ("o", "0.55", "--"), "eta table": ("v", "#CC79A7", ":"), "full table": ("^", "#D55E00", "-."),
           "net without hits": ("s", "0.25", "-"), "chosen net": ("D", "#009E73", "-")}
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for a, t in zip(ax, OTHER):
        for k, (mk, col, ls) in sty.items():
            lab = k if k != "chosen net" else f"net with hits ({CHOICE[t][1]}, {nice[CHOICE[t][0]].lstrip('+ ')})"
            a.plot(mid, curves[(t, "prompt", k, "eta")], marker=mk, color=col, ls=ls, ms=3.5, lw=1.1, label=lab)
            a.plot(mid, curves[(t, "disp", k, "eta")], marker=mk, color=col, ls="none", ms=5, mfc="none", mew=0.7)
        a.set_yscale("log")
        for axis in (a.yaxis.set_major_formatter, a.yaxis.set_minor_formatter):
            axis(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "1235" else ""))
        a.set_xlabel(r"true $|\eta|$")
        a.set_ylabel(f"1σ resolution {NAME[t]}")
        a.set_title(f"{NAME[t].split(' [')[0]}: prompt test (lines), displaced test (open)", fontsize=9)
        a.grid(True, which="both", ls=":", color="0.85")
        a.legend(fontsize=7.5, frameon=False)
    fig.savefig(HERE / "plots" / "other_vs_eta.pdf")
    fig.savefig(HERE / "plots" / "other_vs_eta.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
