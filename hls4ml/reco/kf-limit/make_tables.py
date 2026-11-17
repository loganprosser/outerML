"""results.json -> tables.md (markdown tables) + kf_limit.png (beam) + kf_limit_free.png.  usage: make_tables.py"""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lib as L

R = json.load(open(L.HERE / "results.json"))
PT = (2, 5, 10, 30, 65, 100, 135, np.inf)
BINS = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(PT[:-1], PT[1:])]
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
REGS = ("all", "barrel", "transition", "endcap")
MAINF = ["official KF", "firmware KF", "ours + LUT", "improved KF (K4c) + LUT"]
SHORT = {"official KF": "official KF", "firmware KF": "firmware KF", "ours + LUT": "ours (kf-holistic final + LUT)", "improved KF (K4c) + LUT": "improved KF (K4c + LUT)", "official KF + LUT": "official KF + LUT", "ours (kf-holistic final)": "ours, no LUT"}
OWN = {"official KF": "L0p", "firmware KF": "L0p", "official KF + LUT": "L0p", "ours + LUT": "L4", "improved KF (K4c) + LUT": "L4", "ours (kf-holistic final)": "L4"}
md = []


def fmt(c, f, s):
    r = c["ratio"][f][s]
    return f"{r['r']:.2f} ({r['lo']:.2f}-{r['hi']:.2f})"


for mode in ("beam", "free"):
    m = R[mode]
    pars = ("d0", "z0", "phi", "pt", "eta") if mode == "free" else ("z0", "phi", "pt", "eta")
    md.append(f"\n## {mode} mode: measured 1 sigma / Cramer-Rao 1 sigma (bootstrap 16-84 %, B={R['B']}); {m['n_common']} muons\n")
    for reg in REGS:
        for s, ttl in (("L4m", "full limit L4m (measured stub errors, all information)"), ("OWN", "own information set (official, firmware: L0p; ours, improved KF: L4)")):
            md.append(f"\n### |eta| {reg}: ratio to {ttl}\n")
            for p in pars:
                md.append(f"\n{p}: limit 1 sigma [{UNIT[p]}] in the last row of each table = " + ("L4m" if s == "L4m" else "L0p / L4") + "\n")
                md.append("| fit | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                for f in [x for x in m["fits"] if x in SHORT]:
                    row = []
                    for b in BINS:
                        c = m["cells"][f"{p}|{reg}|{b}"]
                        row.append(fmt(c, f, OWN[f] if s == "OWN" else s) if "ratio" in c else "-")
                    md.append(f"| {SHORT[f]} | " + " | ".join(row) + " |")
                if s == "L4m":
                    md.append("| limit L4m [" + UNIT[p] + "] | " + " | ".join(f"{m['cells'][f'{p}|{reg}|{b}']['lim']['L4m']:.4g}" if "lim" in m["cells"][f"{p}|{reg}|{b}"] else "-" for b in BINS) + " |")
                else:
                    md.append("| limit L0p / L4 [" + UNIT[p] + "] | " + " | ".join((f"{m['cells'][f'{p}|{reg}|{b}']['lim']['L0p']:.4g} / {m['cells'][f'{p}|{reg}|{b}']['lim']['L4']:.4g}") if "lim" in m["cells"][f"{p}|{reg}|{b}"] else "-" for b in BINS) + " |")
open(L.HERE / "tables.md", "w").write("\n".join(md))

# ---- figures
xs = np.array([np.sqrt(lo * (hi if np.isfinite(hi) else 200.0)) for lo, hi in zip(PT[:-1], PT[1:])])
STY = {"official KF": ("#c0392b", "o"), "firmware KF": ("#7f8c8d", "s"), "ours + LUT": ("#1f77b4", "^"), "improved KF (K4c) + LUT": ("#2ca02c", "v")}
for mode, fn in (("beam", "kf_limit.png"), ("free", "kf_limit_free.png")):
    m = R[mode]
    pars = ("d0", "z0", "phi", "pt", "eta") if mode == "free" else ("z0", "phi", "pt", "eta")
    fig, ax = plt.subplots(2, len(pars), figsize=(3.3 * len(pars), 5.6), sharex=True, squeeze=False)
    fig.patch.set_facecolor("white")
    for i, reg in enumerate(("barrel", "endcap")):
        for j, p in enumerate(pars):
            a = ax[i, j]
            a.set_facecolor("white")
            for f in MAINF:
                if f not in m["fits"]:
                    continue
                y, lo, hi = [], [], []
                for b in BINS:
                    c = m["cells"][f"{p}|{reg}|{b}"]
                    r = c["ratio"][f]["L4m"] if "ratio" in c else dict(r=np.nan, lo=np.nan, hi=np.nan)
                    y.append(r["r"]), lo.append(r["lo"]), hi.append(r["hi"])
                col, mk = STY[f]
                a.errorbar(xs, y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)], color=col, marker=mk, ms=4, lw=1.2, capsize=2, label=SHORT[f])
            a.axhline(1.0, color="k", lw=0.8)
            a.axhline(1.05, color="k", lw=0.6, ls=":")
            a.set_xscale("log")
            a.set_yscale("log")
            a.set_yticks([0.9, 1, 1.2, 1.5, 2, 3, 4])
            a.set_yticklabels(["0.9", "1", "1.2", "1.5", "2", "3", "4"])
            a.set_ylim(0.88, 4.5)
            a.grid(alpha=0.25)
            a.set_title(f"{p} [{UNIT[p]}], {reg}", fontsize=9)
            if i == 1:
                a.set_xlabel("true pT [GeV]")
            if j == 0:
                a.set_ylabel("measured 1 sigma / limit L4m")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(L.HERE / fn, dpi=140)
    print("wrote", fn)
