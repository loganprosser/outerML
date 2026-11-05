"""Tables and plots for the FPGA-sized d0 / z0 nets (train.py). Per (target, inputs, size) the learning rate with the best mean
holdout NLL is used; numbers are 3-seed means (+- sd), FIXED POINT (18-bit inputs/weights, 20-bit activations, round-to-nearest,
integer bits calibrated on the holdout by quantize.py: 'fixq'; 'fixed' = integer bits from the training maximum) unless marked float. d0 is scored on the displaced test (measuring) and checked on the prompt test (collapse check: slope ~1);
z0 is scored on the prompt test (and checked on the displaced one).
Writes tables/*.tex, tables/results.json, plots/*.{pdf,png}.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/analysis.py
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
from train import LRS, SEEDS, SETS  # noqa: E402

SIZES = ("4x4", "8x8", "16x16", "32x32", "64x64", "128x128")  # 128x128 only with the inner-hit fits
NICE = {"ff": "FastFit only", "ff_xy": "FastFit + xy offsets", "ff_z": "FastFit + z offsets", "ff_local": "FastFit + all offsets"}
COL = {"ff": "0.25", "ff_xy": "#0072B2", "ff_z": "#E69F00", "ff_local": "#009E73"}
for _k in list(NICE):
    NICE[f"{_k}_cl"], COL[f"{_k}_cl"] = NICE[_k].replace(" only", "") + " + inner-hit fits", COL[_k]
# FPGA tiers: (name, d0 net or None = inner-hit circle, z0 net or None = 2-innermost-hit line minus a constant)
TIERS = (("no net", None, None), ("smallest", ("ff_xy_cl", "4x4"), ("ff_z_cl", "4x4")),
         ("recommended", ("ff_cl", "16x16"), ("ff_cl", "8x8")), ("largest useful", ("ff_xy_cl", "32x32"), ("ff_cl", "16x16")))
CL_DSP = 6  # classical inner-hit estimates (classic.py): ~30 multiplies per track (6 DSP), plus 3 square roots and 2 divisions in LUTs
FEAT_DSP = 5  # per-hit offsets on top of FastFit (features_cost.py)
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
ETA_EDGES = np.round(np.arange(0, 2.61, 0.2), 2)
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
slope = lambda p, t: float(np.cov(p, t)[0, 1] / np.var(t, ddof=1))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
# chosen configs for the recommendation (set after looking at the scan)
CHOICE = dict(d0=("ff_cl", "16x16"), z0=("ff_cl", "8x8"))  # z0: shown for comparison; the recommendation is the 2-innermost-hit line, no net


def tests():
    T = {}
    for tag in ("prompt", "disp"):
        d = np.load(HERE / "data" / f"test_{tag}.npz")
        T[tag] = dict(d0=1e4 * d["d0"], z0=1e4 * d["z0"], ff_d0=1e4 * d["X"][:, 3], ff_z0=1e4 * d["X"][:, 4], eta=d["eta"], pt=d["pt"],
                      cl_d0=1e4 * d["X"][:, 3] + d["X"][:, 59], cl_z0=1e4 * d["X"][:, 4] + d["X"][:, 61])  # inner-hit fits, no net
    return T


def pred(r, t, tag, T, kind="fixq"):
    p = r[f"{tag}_{kind}_pred_um"]
    return p if t == "d0" else T[tag]["ff_z0"] + p


def metrics(t, p, T, tag):
    true, b = T[tag][t], T[tag]["eta"] < 0.9
    e = p - true
    return dict(core=s68(e), core_barrel=s68(e[b]), core_endcap=s68(e[~b]), bias=float(np.median(e)),
                rmse=float(np.sqrt(np.mean(e ** 2))), slope=slope(p, true), r=float(np.corrcoef(p, true)[0, 1]))


def main():
    T = tests()
    R = {}
    for size in SIZES:
        for t in ("d0", "z0"):
            for s in SETS:
                if not (HERE / "runs" / size / f"{t}_{s}_lr{LRS[0]:g}_seed{SEEDS[0]}.json").exists():
                    continue
                hold = {lr: np.mean([json.loads((HERE / "runs" / size / f"{t}_{s}_lr{lr:g}_seed{sd}.json").read_text())["best_hold_nll"]
                                     for sd in SEEDS]) for lr in LRS}
                lr = min(hold, key=hold.get)
                runs = [np.load(HERE / "runs" / size / f"{t}_{s}_lr{lr:g}_seed{sd}.npz") for sd in SEEDS]
                metas = [json.loads((HERE / "runs" / size / f"{t}_{s}_lr{lr:g}_seed{sd}.json").read_text()) for sd in SEEDS]
                row = dict(lr=lr, dsp=metas[0]["dsp"], n_in=metas[0]["n_in"], best_step=[m["best_step"] for m in metas], int_bits=metas[0]["int_bits"])
                for kind in ("fixq", "fixed", "float"):
                    for tag in ("prompt", "disp"):
                        m = [metrics(t, pred(r, t, tag, T, kind), T, tag) for r in runs]
                        row[f"{tag}_{kind}"] = {q: float(np.mean([x[q] for x in m])) for q in m[0]}
                        row[f"{tag}_{kind}_sd"] = {q: float(np.std([x[q] for x in m])) for q in m[0]}
                row["pred"] = {tag: np.mean([pred(r, t, tag, T) for r in runs], 0) for tag in ("prompt", "disp")}
                R[(size, t, s)] = row
    ref = {tag: dict(d0=metrics("d0", T[tag]["ff_d0"], T, tag), z0=metrics("z0", T[tag]["ff_z0"], T, tag)) for tag in T}
    ho = np.load(HERE / "data" / "hold_disp.npz")  # constant z0 offsets measured on the holdout tracks (the nets learn their own)
    off = float(np.median(1e4 * (ho["X"][:, 4] - ho["z0"])))
    ref["prompt"]["z0_offset"] = metrics("z0", T["prompt"]["ff_z0"] - off, T, "prompt")
    off_cl = float(np.median(1e4 * ho["X"][:, 4] + ho["X"][:, 61] - 1e4 * ho["z0"]))
    for tag in T:
        ref[tag]["d0_classic"] = metrics("d0", T[tag]["cl_d0"], T, tag)
        ref[tag]["z0_classic"] = metrics("z0", T[tag]["cl_z0"] - off_cl, T, tag)
    for size in SIZES:
        for t in ("d0", "z0"):
            tag = "disp" if t == "d0" else "prompt"
            print(size, t, " | ".join(f"{s}: {R[(size, t, s)][f'{tag}_fixq']['core']:.1f}/{R[(size, t, s)][f'{tag}_fixq']['core_barrel']:.1f} "
                                      f"({R[(size, t, s)]['dsp']} DSP)" for s in SETS if (size, t, s) in R))

    # tables: d0 and z0 scans
    for t, tag, cols in (("d0", "disp", ("core", "core_barrel", "core_endcap")), ("z0", "prompt", ("core", "core_barrel", "core_endcap"))):
        lines = []
        for s in SETS:
            sizes = [sz for sz in SIZES if (sz, t, s) in R]
            for size in sizes:
                r = R[(size, t, s)]
                M, S = r[f"{tag}_fixq"], r[f"{tag}_fixq_sd"]
                extra = (f"{r['prompt_fixq']['slope']:.2f}" if t == "d0" else f"{M['bias']:+.1f}")
                lines.append(f"{NICE[s] if size == sizes[0] else ''} & {size.replace('x', '$\\times$')} & {r['n_in']} & {r['dsp']} & "
                             + " & ".join(f"{M[c]:.1f}$\\pm${S[c]:.1f}" if c != "core_endcap" else f"{M[c]:.1f}" for c in cols)
                             + f" & {r[f'{tag}_float']['core']:.1f} & {extra} \\\\")
            lines.append(r"\midrule")
        F = ref[tag][t]
        if t == "d0":
            lines.append(f"FastFit itself & -- & -- & 0 & {F['core']:.1f} & {F['core_barrel']:.1f} & {F['core_endcap']:.1f} & -- & {ref['prompt']['d0']['slope']:.2f} \\\\")
            Cc = ref[tag]["d0_classic"]
            lines.append(f"inner-hit circle, no net & -- & -- & $\\sim${CL_DSP} & {Cc['core']:.1f} & {Cc['core_barrel']:.1f} & {Cc['core_endcap']:.1f} & -- & {ref['prompt']['d0_classic']['slope']:.2f} \\\\")
        else:
            O = ref["prompt"]["z0_offset"]
            lines.append(f"FastFit itself & -- & -- & 0 & {F['core']:.1f} & {F['core_barrel']:.1f} & {F['core_endcap']:.1f} & -- & {F['bias']:+.1f} \\\\")
            lines.append(f"FastFit $-$ {off:.0f}\\um & -- & -- & 0 & {O['core']:.1f} & {O['core_barrel']:.1f} & {O['core_endcap']:.1f} & -- & {O['bias']:+.1f} \\\\")
            Cc = ref[tag]["z0_classic"]
            lines.append(f"2 innermost hits, no net & -- & -- & $\\sim${CL_DSP} & {Cc['core']:.1f} & {Cc['core_barrel']:.1f} & {Cc['core_endcap']:.1f} & -- & {Cc['bias']:+.1f} \\\\")
        (HERE / "tables" / f"scan_{t}.tex").write_text("\n".join(lines) + "\n")

    # pareto plot: core vs DSP (fixed point)
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    for i, (t, tag) in enumerate((("d0", "disp"), ("z0", "prompt"))):
        for j, (q, lab) in enumerate((("core", "all $|\\eta|$"), ("core_barrel", "barrel $|\\eta|<0.9$"))):
            a = ax[i, j]
            for s in SETS:
                sizes = [sz for sz in SIZES if (sz, t, s) in R]
                x = [R[(sz, t, s)]["dsp"] for sz in sizes]
                y = [R[(sz, t, s)][f"{tag}_fixq"][q] for sz in sizes]
                e = [R[(sz, t, s)][f"{tag}_fixq_sd"][q] for sz in sizes]
                a.errorbar(x, y, e, fmt="s--" if s.endswith("_cl") else "o-", color=COL[s], ms=4, lw=1.2, capsize=2, label=NICE[s],
                           mfc="white" if s.endswith("_cl") else COL[s])
                for xx, yy, sz in zip(x, y, sizes):
                    if s == ("ff_xy_cl" if t == "d0" else "ff_z_cl"):
                        a.annotate(sz, (xx, yy), textcoords="offset points", xytext=(3, -9), fontsize=6.5, color="0.4")
            a.axhline(ref[tag][t][q], color="0.5", ls="--", lw=1)
            a.text(5, ref[tag][t][q], " FastFit", va="bottom", fontsize=7, color="0.4")
            cq = ref[tag][f"{t}_classic"][q]
            a.axhline(cq, color="#CC79A7", ls="-.", lw=1)
            a.text(5, cq, " inner-hit fit, no net", va="bottom", fontsize=7, color="#CC79A7")
            a.axvline(2000, color="#D55E00", ls=":", lw=1)
            a.set_xscale("log")
            a.set_xlim(4, 30000)
            a.axvline(12288, color="k", ls="-", lw=0.8)
            a.set_xlabel("DSPs per net (VU13P: 12,288)")
            a.set_ylabel(f"${t[0]}_0$ 1σ resolution [$\\mu$m]")
            a.set_title(f"${t[0]}_0$, {lab}, " + ("displaced test (measuring)" if t == "d0" else "prompt test"), fontsize=9)
            a.grid(True, which="both", ls=":", color="0.85")
    ax[0, 0].legend(fontsize=6, frameon=False, ncol=2, loc="upper right")
    fig.savefig(HERE / "plots" / "pareto.pdf")
    fig.savefig(HERE / "plots" / "pareto.png", dpi=170)
    plt.close(fig)

    # chosen configs: vs eta, by pT, scatter
    cd, cz = R[(CHOICE["d0"][1], "d0", CHOICE["d0"][0])], R[(CHOICE["z0"][1], "z0", CHOICE["z0"][0])]
    ffd = R[(CHOICE["d0"][1], "d0", "ff")]
    mid = (ETA_EDGES[:-1] + ETA_EDGES[1:]) / 2
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3), layout="constrained")
    for a, (t, tag, title) in zip(ax, (("d0", "disp", "$d_0$, displaced test"), ("d0", "prompt", "$d_0$, prompt test"), ("z0", "prompt", "$z_0$, prompt test"))):
        Tt = T[tag]
        bins = [(Tt["eta"] >= lo) & (Tt["eta"] < hi) for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:])]
        curves = [("FastFit", Tt[f"ff_{t}"], "o--", "0.55")]
        if t == "d0":
            curves += [("inner-hit circle, no net", Tt["cl_d0"], "^-.", "#CC79A7"),
                       (f"{NICE['ff']} {CHOICE['d0'][1]}", ffd["pred"][tag], "s-", COL["ff"]),
                       (f"{NICE[CHOICE['d0'][0]]} {CHOICE['d0'][1]}", cd["pred"][tag], "D-", COL[CHOICE["d0"][0]])]
            if tag == "prompt":
                curves.append(("predict 0", np.zeros_like(Tt["d0"]), "k:", "k"))
        else:
            curves += [(f"FastFit $-$ {off:.0f} µm", Tt["ff_z0"] - off, "s:", "0.3"),
                       ("2 innermost hits, no net", Tt["cl_z0"] - off_cl, "^-.", "#CC79A7"),
                       (f"{NICE[CHOICE['z0'][0]]} {CHOICE['z0'][1]}", cz["pred"][tag], "D-", COL[CHOICE["z0"][0]])]
        for lab, p, fmt, c in curves:
            a.plot(mid, [s68(p[m] - Tt[t][m]) for m in bins], fmt, color=c, ms=3.5, lw=1.2, label=lab)
        a.set_yscale("log")
        a.set_xlabel(r"true $|\eta|$")
        a.set_ylabel(r"1σ resolution [$\mu$m]")
        a.set_title(title, fontsize=9)
        a.grid(True, which="both", ls=":", color="0.85")
        a.legend(fontsize=6.5, frameon=False)
    fig.savefig(HERE / "plots" / "chosen_vs_eta.pdf")
    fig.savefig(HERE / "plots" / "chosen_vs_eta.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7), layout="constrained")
    for i, (tag, lim) in enumerate((("prompt", 40), ("disp", 300))):
        Tt = T[tag]
        b = (Tt["eta"] < 0.9) & ((np.abs(Tt["d0"]) < lim) if tag == "disp" else True)
        for a, (lab, p, c) in zip(ax[i], (("FastFit", Tt["ff_d0"], "0.5"), (f"{NICE['ff']} {CHOICE['d0'][1]}", ffd["pred"][tag], "tab:red"),
                                           (f"{NICE[CHOICE['d0'][0]]} {CHOICE['d0'][1]}", cd["pred"][tag], "tab:blue"))):
            tt, pp = Tt["d0"][b], p[b]
            a.scatter(tt, np.clip(pp, -1.6 * lim, 1.6 * lim), s=3, alpha=0.2, lw=0, color=c, rasterized=True)
            a.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
            a.set_xlim(-lim, lim), a.set_ylim(-1.6 * lim, 1.6 * lim)
            a.set_title(f"{lab}, fixed point\n{tag} test, barrel: r {np.corrcoef(pp, tt)[0, 1]:.3f}, slope {slope(pp, tt):.2f}, 1σ resolution {s68(pp - tt):.1f} µm",
                        fontsize=7.5)
            a.set_xlabel(r"true $d_0$ [$\mu$m]")
            a.set_ylabel(r"predicted $d_0$ [$\mu$m]")
            a.grid(alpha=0.2)
    fig.savefig(HERE / "plots" / "chosen_scatter.pdf", dpi=200)
    fig.savefig(HERE / "plots" / "chosen_scatter.png", dpi=150)
    plt.close(fig)

    # no collapse: barrel prompt tracks by true pT, FastFit vs a prompt-trained net (hits-signal, 256x128 FastFit only:
    # it shrinks to 0) vs the chosen FPGA d0 net
    hs = HERE.parent / "hits-signal" / "runs"
    shrink = np.mean([np.load(hs / f"prompt_ff_lr0.003_seed{sd}.npz")["prompt_pred_um"] for sd in SEEDS], 0)
    Tt = T["prompt"]
    fig, ax = plt.subplots(3, 5, figsize=(16, 10), sharex=True, sharey=True, layout="constrained")
    rows = (("FastFit", Tt["ff_d0"], "0.5"), ("prompt-trained net\n(256x128, FastFit only)", shrink, "tab:red"),
            (f"FPGA net: {NICE[CHOICE['d0'][0]]}\n{CHOICE['d0'][1]}, flat-trained, fixed point", cd["pred"]["prompt"], "tab:blue"))
    for i, (lab, p, c) in enumerate(rows):
        for j, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
            b = (Tt["eta"] < 0.9) & (Tt["pt"] >= lo) & (Tt["pt"] < hi)
            a, tt, pp = ax[i, j], Tt["d0"][b], p[b]
            a.scatter(tt, np.clip(pp, -40, 40), s=3, alpha=0.25, lw=0, color=c, rasterized=True)
            a.plot([-40, 40], [-40, 40], "k--", lw=0.8)
            a.set_xlim(-40, 40), a.set_ylim(-40, 40)
            a.set_title((f"$p_T\\geq${lo:g} GeV" if np.isinf(hi) else f"{lo:g}–{hi:g} GeV")
                        + f"\nr {np.corrcoef(pp, tt)[0, 1]:.2f}  slope {slope(pp, tt):.2f}  1σ resolution {s68(pp - tt):.1f} µm", fontsize=8)
            if j == 0:
                a.set_ylabel(f"{lab}\npredicted $d_0$ [$\\mu$m]", fontsize=8)
            if i == 2:
                a.set_xlabel(r"true $d_0$ [$\mu$m]")
            a.grid(alpha=0.2)
    fig.suptitle("Barrel prompt test tracks by true $p_T$: the flat-trained FPGA net measures (slope near 1), the prompt-trained net shrinks to 0", fontsize=11)
    fig.savefig(HERE / "plots" / "no_collapse.pdf", dpi=200)
    fig.savefig(HERE / "plots" / "no_collapse.png", dpi=130)
    plt.close(fig)

    lines = []
    Tt = T["disp"]
    for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        s = (Tt["eta"] < 0.9) & (Tt["pt"] >= lo) & (Tt["pt"] < hi)
        lines.append((f"$\\geq${lo}" if np.isinf(hi) else f"{lo}--{hi}") + f" & {int(s.sum()):,} & {s68(Tt['ff_d0'][s] - Tt['d0'][s]):.1f} & "
                     f"{s68(ffd['pred']['disp'][s] - Tt['d0'][s]):.1f} & {s68(cd['pred']['disp'][s] - Tt['d0'][s]):.1f} \\\\")
    (HERE / "tables" / "chosen_by_pt.tex").write_text("\n".join(lines) + "\n")

    # FPGA tiers: total DSPs (nets + inner-hit fits + per-hit offsets when used) and resolution, fixed point
    lines = []
    for name, dn, zn in TIERS:
        sets = [c[0] for c in (dn, zn) if c]
        cost = sum(R[(c[1], t, c[0])]["dsp"] for c, t in ((dn, "d0"), (zn, "z0")) if c) + CL_DSP
        cost += FEAT_DSP if any(any(k in st for k in ("xy", "_z", "local")) for st in sets) else 0
        D = R[(dn[1], "d0", dn[0])]["disp_fixq"] if dn else ref["disp"]["d0_classic"]
        Dp = R[(dn[1], "d0", dn[0])]["prompt_fixq"] if dn else ref["prompt"]["d0_classic"]
        Z = R[(zn[1], "z0", zn[0])]["prompt_fixq"] if zn else ref["prompt"]["z0_classic"]
        short = lambda k: ({"ff": "FF", "ff_local": "FF + all off.", "ff_xy": "FF + xy off.", "ff_z": "FF + z off."}[k.removesuffix("_cl")]
                           + (" + inner fits" if k.endswith("_cl") else ""))
        lab = lambda c, t: f"{c[1].replace('x', '$\\times$')}: {short(c[0])}" if c else ("inner-hit circle" if t == "d0" else "2 innermost hits")
        lines.append(f"{name} & {lab(dn, 'd0')} & {lab(zn, 'z0')} & {cost} & {D['core']:.1f} & {D['core_barrel']:.1f} & {Dp['slope']:.2f} & "
                     f"{Z['core']:.1f} & {Z['core_barrel']:.1f} \\\\")
    (HERE / "tables" / "tiers.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # sigma calibration of the chosen nets (fixed point): fraction of tracks inside +-1 and +-2 predicted sigma, 3-seed mean
    cover = {}
    for t, (sset, size) in CHOICE.items():
        lr = R[(size, t, sset)]["lr"]
        for tag in ("prompt", "disp"):
            c = []
            for sd in SEEDS:
                r = np.load(HERE / "runs" / size / f"{t}_{sset}_lr{lr:g}_seed{sd}.npz")
                e, sg = pred(r, t, tag, T) - T[tag][t], r[f"{tag}_fixq_sigma_um"]
                c.append((np.mean(np.abs(e) < sg), np.mean(np.abs(e) < 2 * sg)))
            cover[f"{t}|{tag}"] = np.mean(c, 0).tolist()
    print("coverage", cover)

    (HERE / "tables" / "results.json").write_text(json.dumps(dict(
        results={"|".join(k): {q: v for q, v in r.items() if q != "pred"} for k, r in R.items()}, ref=ref, z0_offset_um=off,
        choice=CHOICE, feature_dsp=FEAT_DSP, coverage=cover), indent=1))


if __name__ == "__main__":
    main()
