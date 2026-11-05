"""Would more resources help? All five parameters: net size from 4x4 to 128x128 (train.py; 128x128 only with the inner-hit
fits), the chosen inputs at 16x16 and 64x64 trained on 25% / 50% of the training tracks (learning curve: is it the data?), and XGBoost BDTs
(bdt.py) instead of nets. Same metrics as analysis.py / other.py, fixed point: d0, phi, pT, eta on the displaced test, z0 on
the prompt test. Sizes and BDT settings are chosen on the holdout tracks. Cost as a share of the VU13P: DSPs for nets (12,288), estimated LUTs for BDTs (1.728M; rough, +-2x).
Writes tables/scaling.json, tables/{scaling,learning,config}.tex, plots/scaling.{pdf,png}.

Run from outerML (after bdt.py):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/scaling.py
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
from analysis import CL_DSP, FEAT_DSP  # noqa: E402
from other import err, met, runs  # noqa: E402
from train import SETS, TARGETS, forward_fx  # noqa: E402

SIZES = ("4x4", "8x8", "16x16", "32x32", "64x64", "128x128")
NN_SETS = ("ff", "ff_cl", "ff_local", "ff_local_cl")
CHOSEN = dict(d0=("ff_cl", "16x16"), z0=("ff_cl", "8x8"), phi=("ff_cl", "8x8"), pt=("ff_local", "8x8"), eta=("ff_cl", "8x8"))
TAG = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
NAME = dict(d0=r"$d_0$ [$\mu$m]", z0=r"$z_0$ [$\mu$m]", phi=r"$\phi$ [mrad]", pt=r"$p_T$ [%]", eta=r"$\eta$ [$10^{-4}$]")
DSP_CHIP, LUT_CHIP = 12_288, 1_728_000
FRACS = (0.25, 0.5)
LC_SIZES = ("16x16", "64x64")  # learning curve: the chosen inputs of each parameter at these sizes
tex = lambda t: NAME[t].replace("%", "\\%")  # for the LaTeX tables
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})


def main():
    T = {tag: dict(np.load(HERE / "data" / f"test_{tag}.npz")) for tag in ("prompt", "disp")}
    ho = dict(np.load(HERE / "data" / "hold_disp.npz"))
    nn = {}  # (target, size, inputs) -> 3-seed mean metrics, sd of the core width, DSPs
    for t in TARGETS:
        d = T[TAG[t]]
        for size in SIZES + tuple(f"{z}_frac{f:g}" for z in LC_SIZES for f in FRACS):
            for s in NN_SETS:
                rs = runs(size, t, s)
                if rs is None:
                    continue
                m = [met(err(t, d, r[f"{TAG[t]}_fixq_pred_um"]), d) for _, r in rs]
                nn[(t, size, s)] = dict(dsp=rs[0][0]["dsp"], core_sd=float(np.std([x["core"] for x in m])), hold_core=hold_core(rs, ho),
                                        best_step=float(np.median([x["best_step"] for x, _ in rs])), **{q: float(np.mean([x[q] for x in m])) for q in m[0]})
    ff = {t: met(err(t, T[TAG[t]], 1e4 * T[TAG[t]]["X"][:, 3] if t == "d0" else np.zeros(len(T[TAG[t]]["d0"]))), T[TAG[t]]) for t in TARGETS}

    # BDTs: per (target, inputs, depth, trees) the learning rate with the best holdout core width (fixed point)
    bdt = {}
    for r in json.loads((HERE / "tables" / "bdt.json").read_text()):
        k = (r["target"], r["inputs"], r["depth"], r["trees"])
        if k not in bdt or r["hold_fixed"]["core"] < bdt[k]["hold_fixed"]["core"]:
            bdt[k] = r
    bdt = {k: dict(luts=r["luts"], lr=r["lr"], hold_core=r["hold_fixed"]["core"], float_core=r[f"{TAG[k[0]]}_float"]["core"], **r[f"{TAG[k[0]]}_fixed"])
           for k, r in bdt.items()}

    S = {}
    for t in TARGETS:
        cs, csz = CHOSEN[t]
        c = nn[(t, csz, cs)]
        full = {k: v for k, v in nn.items() if k[0] == t and "frac" not in k[1]}
        pick = lambda keys, D: min(keys, key=lambda k: D[k]["hold_core"])  # chosen on the holdout tracks, reported on the test
        best_in = pick([k for k in full if full[k]["dsp"] <= 2000], full)
        best_any = pick(list(full), full)
        bt = {k: v for k, v in bdt.items() if k[0] == t and k[1] == "ff_local_cl"}
        cheap = pick([k for k in bt if bt[k]["luts"] / LUT_CHIP <= c["dsp"] / DSP_CHIP], bt)  # same share of the chip as the chosen net
        best_bdt = pick(list(bt), bt)
        S[t] = dict(fastfit=ff[t], chosen=dict(key=[csz, cs], **c), best_nn=dict(key=list(best_in[1:]), **full[best_in]),
                    best_any=dict(key=list(best_any[1:]), **full[best_any]), bdt_cheap=dict(key=list(cheap[2:]), **bt[cheap]),
                    bdt_best=dict(key=list(best_bdt[2:]), **bt[best_bdt]),
                    learning={z: {f"{f:g}": nn.get((t, z if f == 1 else f"{z}_frac{f:g}", cs)) for f in FRACS + (1,)} for z in LC_SIZES})
        print(t, " | ".join(f"{k} {v['key']} {v['core']:.4g}/{v['core_barrel']:.4g}" for k, v in S[t].items() if "key" in v),
              "| learning", {z: {f: v and round(v["core"], 4) for f, v in L.items()} for z, L in S[t]["learning"].items()})
    S["bdt_cheap_total_luts"] = sum(S[t]["bdt_cheap"]["luts"] for t in TARGETS)
    print(f"all five as BDTs at the chosen nets' chip shares: {S['bdt_cheap_total_luts'] / 1e3:.1f}k LUTs ({100 * S['bdt_cheap_total_luts'] / LUT_CHIP:.2f}%)")
    (HERE / "tables" / "scaling.json").write_text(json.dumps(dict(summary=S, nn={"|".join(k): v for k, v in nn.items()},
                                                                  bdt={"|".join(map(str, k)): v for k, v in bdt.items()}), indent=1))

    # plot: core width vs share of the chip, nets (DSPs) and BDTs (LUTs), all |eta| (top) and barrel (bottom)
    fig, ax = plt.subplots(5, 2, figsize=(7.2, 10.5), layout="constrained")
    sty = {"ff": ("0.45", "o", "net, FastFit only"), "ff_cl": ("#0072B2", "s", "net, + inner-hit fits"),
           "ff_local": ("#009E73", "^", "net, + hit offsets"), "ff_local_cl": ("#E69F00", "D", "net, + offsets + inner fits")}
    for i, t in enumerate(TARGETS):
        for j, q in enumerate(("core", "core_barrel")):
            a = ax[i, j]
            for s, (col, mk, lab) in sty.items():
                pts = [(100 * nn[(t, z, s)]["dsp"] / DSP_CHIP, nn[(t, z, s)][q]) for z in SIZES if (t, z, s) in nn]
                a.plot(*zip(*pts), marker=mk, color=col, ms=3.5, lw=1.1, label=lab)
            for s, lsty, lab in (("ff_local_cl", "-", "BDT, all inputs"), ("ff", "--", "BDT, FastFit only")):
                a.plot(*zip(*front([(100 * v["luts"] / LUT_CHIP, v["hold_core"], v[q]) for k, v in bdt.items() if k[0] == t and k[1] == s])), marker="v", color="#CC79A7", ls=lsty, ms=3.5, lw=1.1, label=lab)
            cs, csz = CHOSEN[t]
            a.plot(100 * nn[(t, csz, cs)]["dsp"] / DSP_CHIP, nn[(t, csz, cs)][q], "*", color="k", ms=11, zorder=5, label="chosen net")
            a.axhline(ff[t][q], color="0.5", ls=":", lw=1)
            a.axvline(100 * 2000 / DSP_CHIP, color="#D55E00", ls=":", lw=1)
            a.text(0.012, ff[t][q], "FastFit", va="bottom", fontsize=6.5, color="0.4")
            lo = min(min(v[q] for k, v in nn.items() if k[0] == t), min(v[q] for k, v in bdt.items() if k[0] == t))
            a.set(xscale="log", xlim=(0.01, 300), ylim=(0.9 * lo, 1.1 * max(ff[t][q], lo)), ylabel=f"1σ resolution {NAME[t]}")
            a.set_title(f"{NAME[t].split(' [')[0]}, {'all $|\\eta|$' if q == 'core' else 'barrel $|\\eta|<0.9$'}", fontsize=8)
            if i == len(TARGETS) - 1:
                a.set_xlabel("share of the VU13P [%] (nets: DSPs; BDTs: LUTs, estimated)", fontsize=7)
            a.grid(True, which="both", ls=":", color="0.88")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=4, fontsize=7, frameon=False)
    ax[0, 0].text(100 * 2000 / DSP_CHIP, ax[0, 0].get_ylim()[1], " ~2k-DSP\n budget", color="#D55E00", fontsize=6, va="top")
    fig.savefig(HERE / "plots" / "scaling.pdf")
    fig.savefig(HERE / "plots" / "scaling.png", dpi=150)
    plt.close(fig)

    sig = lambda x: f"{x:.3g}" if abs(x) >= 100 else f"{x:#.3g}"  # 3 significant digits, keeping trailing zeros (2.00)
    cell = lambda v: f"{sig(v['core'])} ({sig(v['core_barrel'])})"
    size = lambda k: k.replace("x", "$\\times$")
    short = dict(ff="FF only", ff_cl="+ fits", ff_local="+ offsets", ff_local_cl="+ offsets + fits")
    bd = lambda v: f"{v['key'][1]}$\\times$d{v['key'][0]}, {100 * v['luts'] / LUT_CHIP:.2g}\\%"
    lines = [f"{tex(t)} & {cell(S[t]['fastfit'])} & {cell(S[t]['chosen'])} & {S[t]['chosen']['dsp']} & {cell(S[t]['best_any'])} & "
             f"{size(S[t]['best_any']['key'][0])} {short[S[t]['best_any']['key'][1]]}, {S[t]['best_any']['dsp']:,} & "
             f"{cell(S[t]['bdt_cheap'])} & {bd(S[t]['bdt_cheap'])} & {cell(S[t]['bdt_best'])} & {bd(S[t]['bdt_best'])} \\\\" for t in TARGETS]
    (HERE / "tables" / "scaling.tex").write_text("\n".join(lines) + "\n")
    built = dict(ff_cl="FastFit + inner-hit fits", ff_local="FastFit + per-hit offsets")
    lines = [f"{tex(t)} & {size(S[t]['chosen']['key'][0])} on {built[S[t]['chosen']['key'][1]]} & {S[t]['chosen']['dsp']} & "
             f"{cell(S[t]['fastfit'])} & {cell(S[t]['chosen'])} \\\\" for t in TARGETS]
    total = sum(S[t]["chosen"]["dsp"] for t in TARGETS) + CL_DSP + FEAT_DSP
    lines += [r"\midrule", f"inputs & inner-hit fits + per-hit offsets & {CL_DSP + FEAT_DSP} & & \\\\",
              f"total & & {total} & \\multicolumn{{2}}{{l}}{{{100 * total / DSP_CHIP:.1f}\\% of the VU13P DSPs}} \\\\"]
    (HERE / "tables" / "config.tex").write_text("\n".join(lines) + "\n")
    lines = [f"{tex(t)} & " + " & ".join(cell(S[t]["learning"][z][f]) if S[t]["learning"][z][f] else "--" for z in LC_SIZES for f in ("0.25", "0.5", "1"))
             + " \\\\" for t in TARGETS]
    (HERE / "tables" / "learning.tex").write_text("\n".join(lines) + "\n")


def front(pts):
    """BDT cost front: (cost, test value) of the configs whose holdout core width beats every cheaper one (the barrel panels use
    the same configs)"""
    out, best = [], np.inf
    for cost, hold, test in sorted(pts):
        if hold < best:
            out.append((cost, test))
            best = hold
    return out


def hold_core(rs, ho):
    """3-seed mean core width on the holdout tracks, fixed point with the calibrated bits (for choosing, as for the BDTs)"""
    out = []
    for m, _ in rs:
        cols = SETS[m["inputs"]]
        W = [(np.array(w), np.array(b)) for w, b in m["weights"]]
        mu = forward_fx(W, (ho["X"][:, cols] - np.array(m["x_mean"])) / np.array(m["x_std"]), m["int_bits_cal"])[0]
        out.append(met(err(m["target"], ho, mu[:, 0] * m["y_std"] + m["y_mean"]), ho)["core"])
    return float(np.mean(out))


if __name__ == "__main__":
    main()
