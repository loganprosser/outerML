"""Figures and numbers for reco-study/summary.tex, from extras.json, study_data_recog.json, study_data_recor2.json and
tables/bdt_data_reco{g,r2}.json (all made on lnx4555). Units: d0, z0 um (z0 drawn in mm), phi mrad, pT: pT_pred / pT_true - 1 in %,
eta 1e-4; 1σ resolution = half the 15.87-84.13% interval. d0, phi, pT, eta on the displaced test tracks, z0 on the prompt ones.
Writes plots/{ladder,ml}.png and numbers.json.

Run from outerML:  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/reco/reco-study/make_plots.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
TS = ("d0", "z0", "phi", "pt", "eta")
SAMPLE = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
UNIT = dict(d0=(1, r"$d_0$ [$\mu$m]"), z0=(1e-3, r"$z_0$ [mm]"), phi=(1, r"$\phi$ [mrad]"), pt=(1, r"$p_T$ [%]"), eta=(1, r"$\eta$ [$10^{-4}$]"))
BUDGET = 25_000  # LUTs: about the chip share of a 100-200 DSP net on a VU13P (1.73M LUTs, 12,288 DSPs)
X_SAMPLE = dict(d0="test_disp", z0="test_prompt", phi="test_disp", pt="test_disp", eta="test_disp")
NUM = {}


def load(name):
    return json.loads((HERE / name).read_text())


def bdt_best(rows, t, sample, budget=None):
    """per target: the BDT (any inputs) with the best holdout core, optionally within a LUT budget; its test core"""
    pool = [r for r in rows if r["target"] == t and (budget is None or r["luts"] <= budget)]
    b = min(pool, key=lambda r: r["hold_fixed"]["core"])
    return dict(all=b[f"{sample}_fixed"]["core"], barrel=b[f"{sample}_fixed"]["core_barrel"], luts=b["luts"], depth=b["depth"],
                trees=b["trees"], inputs=b["inputs"])


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", color="0.7")
    ax.set_axisbelow(True)


def ladder(E, G, R):
    """classical fits only"""
    rows = [("FastFit (equal weights)", lambda t: E[X_SAMPLE[t]][t]["FastFit"]), ("W: hit-error weighted", lambda t: E[X_SAMPLE[t]][t]["W"]),
            ("W + scattering", lambda t: G[t][SAMPLE[t]]["G"]), ("W, both sensors", lambda t: E[X_SAMPLE[t]][t]["W2"]),
            ("W, drop worst hit", lambda t: E[X_SAMPLE[t]][t]["WR"]), ("W, both sensors, drop worst hit", lambda t: R[t][SAMPLE[t]]["R2"])]
    NUM["ladder"] = {t: {lab: dict(all=f(t)["all"], barrel=f(t)["barrel"]) for lab, f in rows} for t in TS}
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.6), layout="constrained", sharey=True)
    y = np.arange(len(rows))[::-1]
    for a, t in zip(ax, TS):
        k, lab = UNIT[t]
        v = np.array([f(t)["all"] for _, f in rows]) * k
        b = np.array([f(t)["barrel"] for _, f in rows]) * k
        a.hlines(y, np.minimum(v, b), np.maximum(v, b), color="0.8", lw=1.2)
        a.plot(v, y, "o", color="#0072B2", ms=7, label="all tracks")
        a.plot(b, y, "D", color="#D55E00", ms=6, mfc="white", mew=1.6, label="barrel |η| < 0.9")
        for yi, vi in zip(y, v):
            a.text(vi * 1.12, yi + 0.18, f"{vi:.3g}", va="bottom", fontsize=9, color="0.2")
        a.set_xscale("log")
        a.set_xlim(min(b.min(), v.min()) * 0.7, v.max() * 2.5)
        a.set_ylim(-0.6, len(rows) - 0.3)
        a.set_title(f"{lab}, 1σ resolution", fontsize=11)
        style(a)
    ax[0].set_yticks(y, [r[0] for r in rows])
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, fontsize=10, loc="outside upper center")
    fig.savefig(HERE / "plots" / "ladder.png", dpi=200)
    plt.close(fig)


def ml(G, R, BG, BR):
    """what the nets, BDTs and the lookup table add on top of each base fit"""
    bases = (("W + scattering", "G", G, BG), ("both sensors, drop worst hit", "R2", R, BR))
    labels = ("base fit", "+ lookup table (0 DSP)", "+ net 8×8", "+ best net (≤ 64×64)", f"+ BDT ≤ {BUDGET // 1000}k LUTs", "+ best BDT (any size)")
    out = {}
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.8), layout="constrained", sharey=True)
    for a, t in zip(ax, TS):
        k, lab = UNIT[t]
        out[t] = {}
        for j, (bname, key, S, B) in enumerate(bases):
            r = S[t][SAMPLE[t]]
            nets = {m: v for m, v in r.items() if m.startswith("net ")}
            n8 = min((m for m in nets if m.startswith("net 8x8")), key=lambda m: nets[m]["all"])
            nb = min(nets, key=lambda m: nets[m]["all"])
            vals = [r[key], r[f"{key} + LUT"], nets[n8], nets[nb], bdt_best(B, t, SAMPLE[t], BUDGET), bdt_best(B, t, SAMPLE[t])]
            out[t][bname] = {lb: v for lb, v in zip(labels, vals)}
            out[t][bname]["+ net 8×8"]["name"], out[t][bname]["+ best net (≤ 64×64)"]["name"] = n8, nb
            y = np.arange(len(labels))[::-1] + (0.12 if j == 0 else -0.12)
            a.plot([v["all"] * k for v in vals], y, "o" if j == 0 else "D", ms=7, color="0.55" if j == 0 else "#0072B2", label=f"base: {bname}")
        a.set_title(f"{lab}, 1σ resolution", fontsize=11)
        lo = min(v["all"] for b in out[t].values() for v in b.values()) * k
        hi = max(v["all"] for b in out[t].values() for v in b.values()) * k
        a.set_xlim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        a.grid(True, axis="y", linestyle=":", color="0.85")
        style(a)
    ax[0].set_yticks(np.arange(len(labels))[::-1], labels)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, fontsize=10, loc="outside upper center")
    fig.savefig(HERE / "plots" / "ml.png", dpi=200)
    plt.close(fig)
    NUM["ml"] = out


def main():
    (HERE / "plots").mkdir(exist_ok=True)
    E, G, R = load("extras.json"), load("study_data_recog.json"), load("study_data_recor2.json")
    BG, BR = load("tables/bdt_data_recog.json"), load("tables/bdt_data_recor2.json")
    ladder(E, G, R)
    ml(G, R, BG, BR)
    NUM["by_pt"] = {t: {m: R[t][SAMPLE[t]][m] for m in ("FastFit", "R2", "R2 + LUT")} | {"best net": NUM["ml"][t]["both sensors, drop worst hit"]["+ best net (≤ 64×64)"]}
                    for t in TS}
    (HERE / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    for t in TS:
        o = NUM["ml"][t]["both sensors, drop worst hit"]
        print(t, " | ".join(f"{lb} {v['all']:.4g} ({v['barrel']:.3g})" + (f" [{v.get('name', '')}{v.get('dsp', '')}]" if "net" in lb else "")
                            + (f" [{v['luts']:.0f} LUT D{v['depth']} x{v['trees']}]" if "BDT" in lb else "") for lb, v in o.items()))


if __name__ == "__main__":
    main()
