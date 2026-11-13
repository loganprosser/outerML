"""Slide figures: sigma per class, resolution gain per parameter vs pT, absolute resolution vs pT with the Cramer-Rao limit and the sim-hit nets.
Mac: python3 plots_hm.py (needs class_table.json, final_all.json, crlb_summary.json, ../best_vs_sim.json)"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
OK, BL, RD, GR = "#0072B2", "#D55E00", "#E69F00", "#666666"
GROUPS = ["pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf"]
NAMES = ["0-30", "30-65", "65-100", "100-135", ">=135"]
T5 = (("d0", "$d_0$ [$\\mu$m]", 1), ("z0", "$z_0$ [mm]", 1e-3), ("phi", "$\\phi$ [mrad]", 1), ("pt", "$p_T$ [%]", 1), ("eta", "$\\eta$ [$10^{-4}$]", 1))
ax_ = lambda a: (a.grid(True, ls=":", alpha=0.5), a.spines[["top", "right"]].set_visible(False))


def sigma_by_class():
    T = json.load(open(H / "class_table.json"))
    items = [(v["kind"].split(" ")[0] + " " + v["geometry"].replace("barrel ", "b.") + ("\ncentre" if v["parity"].startswith("odd") else "\nboundary"), v) for v in T.values()]
    fig, a = plt.subplots(figsize=(13, 3.8), layout="constrained")
    x = np.arange(len(items))
    a.bar(x - 0.27, [v["stated_um"] for _, v in items], 0.27, color=GR, label="stated: pitch / $\\sqrt{12}$")
    a.bar(x, [v["rms100_um"] for _, v in items], 0.27, color=OK, label="measured: rms of cluster - simhit (|.| < 100 $\\mu$m)")
    a.bar(x + 0.27, [v["s68_um"] for _, v in items], 0.27, color=RD, label="measured: (P84 - P16) / 2")
    a.set_xticks(x, [n for n, _ in items], fontsize=6.5)
    a.set(ylabel="error across the strips [$\\mu$m]")
    a.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    ax_(a)
    fig.savefig(H / "figs/sigma_by_class.png", dpi=150)


def gain_vs_pt(J, model, base="stated", var="R2 chosen + LUT"):
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.4), layout="constrained")
    for a, (t, lab, _) in zip(ax, T5):
        sp = "test_prompt" if t == "z0" else "test_disp"
        r = [J[model][sp][var][t][g] / J[base][sp][var][t][g] for g in GROUPS]
        a.plot(range(5), r, "o-", color=OK, lw=2, label="hit-error model / stated errors")
        a.axhline(1, color=GR, lw=1)
        a.set(xticks=range(5), xticklabels=NAMES, xlabel="true $p_T$ [GeV]", ylabel=f"1$\\sigma$ ratio, {lab}", ylim=(0.8, 1.1))
        a.text(0.03, 0.05, f"all tracks: {J[model][sp][var][t]['all'] / J[base][sp][var][t]['all']:.3f}", transform=a.transAxes, fontsize=9)
        ax_(a)
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(H / "figs/gain_vs_pt.png", dpi=150)


def res_vs_pt(J, C, model, base="stated"):
    B = json.load(open(H.parent / "best_vs_sim.json"))
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.8), layout="constrained")
    for a, (t, lab, k) in zip(ax, T5):
        sp = "test_prompt" if t == "z0" else "test_disp"
        for name, vals, col, ls in (("sim-hit nets", [B["disp"]["param"][t]["sim"][g] for g in GROUPS], GR, "-"),
                                    ("stated errors (current best)", [J[base][sp]["R2 chosen + LUT"][t][g] for g in GROUPS], BL, "-"),
                                    ("class errors (this study)", [J[model][sp]["R2 chosen + LUT"][t][g] for g in GROUPS], OK, "-"),
                                    ("Cramer-Rao, class errors, with scattering", [C[model]["ms"][t][g] for g in GROUPS], OK, ":")):
            a.plot(range(5), np.array(vals) * k, marker="o", color=col, ls=ls, lw=2, label=name)
        a.set(yscale="log", xticks=range(5), xticklabels=NAMES, xlabel="true $p_T$ [GeV]", ylabel=f"1$\\sigma$ resolution, {lab}")
        ax_(a)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False, fontsize=10)
    fig.savefig(H / "figs/res_vs_pt.png", dpi=150)


if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "cls+fpga"
    sigma_by_class()
    J = json.load(open(H / "final_all.json"))
    gain_vs_pt(J, model)
    if (H / "crlb_summary.json").exists():
        res_vs_pt(J, json.load(open(H / "crlb_summary.json")), model)
