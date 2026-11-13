"""Figures from part1.json, ladder.json, info.json (Mac: MPLCONFIGDIR=/private/tmp/mplconfig python3 plots.py). Colour-blind safe (Okabe-Ito)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
P, L, I = (json.loads((HERE / f).read_text()) for f in ("part1.json", "ladder.json", "info.json"))
OI = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.linestyle": ":", "grid.color": "0.85"})
GN = ["<5", "5-30", "30-65", "65-100", "100-135", "≥135"]

# 1. ladder per parameter
steps = [("A", "a\nexact\nsimhits"), ("B", "b\nGaussian\nsmear"), ("C1", "c\nhalf-strip\ngrid"), ("R2 oracle", "d'\nnearest\ncluster"),
         ("R2 first", "d\nfirst\ncluster"), ("R2 chosen", "e\nchi2-\nchosen")]
par = [("d0", r"$d_0$ [$\mu$m]", 1), ("z0", r"$z_0$ [mm]", 1e-3), ("phi", r"$\phi$ [mrad]", 1), ("pt", r"$p_T$ [%]", 1), ("eta", r"$\eta$ [$10^{-4}$]", 1)]
fig, ax = plt.subplots(1, 5, figsize=(21, 4.6), layout="constrained")
for a, (t, lab, k) in zip(ax, par):
    R = L["test"][L["use"][t]]
    for reg, col, ls in (("all", OI[1], "-"), ("barrel", OI[0], "--")):
        y = [R[s][t][reg] * k for s, _ in steps]
        a.plot(range(len(steps)), y, ls, marker="o", color=col, lw=2, label="all tracks" if reg == "all" else r"barrel, $|\eta|<0.9$")
    a.set_xticks(range(len(steps))); a.set_xticklabels([n for _, n in steps], fontsize=7.5)
    a.set_yscale("log"); a.set_ylabel(f"1σ resolution, {lab}"); a.set_title(lab)
    from matplotlib.ticker import FormatStrFormatter
    a.yaxis.set_major_formatter(FormatStrFormatter("%g")); a.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
ax[0].legend(frameon=False)
fig.savefig(HERE / "fig_ladder.png", dpi=170)

# 2. ladder by pT group (ratio to step a)
fig, ax = plt.subplots(1, 5, figsize=(19, 4.2), layout="constrained")
groups = [f"pT {g}" for g in ("0-30", "30-65", "65-100", "100-135", "135-inf")]
for a, (t, lab, k) in zip(ax, par):
    R = L["test"][L["use"][t]]
    for (s, nm), col in zip([x for x in steps if x[0] in ("B", "C1", "R2 first", "R2 chosen")], (OI[5], OI[2], OI[1], OI[3])):
        a.plot(range(5), [R[s][t][g] / R["A"][t][g] for g in groups], marker="o", color=col, lw=2, label=nm.replace("\n", " "))
    a.set_xticks(range(5)); a.set_xticklabels(["0-30", "30-65", "65-100", "100-135", "≥135"]); a.set_xlabel(r"true $p_T$ [GeV]")
    a.set_yscale("log"); a.set_ylabel(f"1σ / 1σ(exact simhits), {lab}"); a.set_title(lab)
    a.yaxis.set_major_formatter(FormatStrFormatter("%g")); a.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
ax[0].legend(frameon=False, fontsize=9)
fig.savefig(HERE / "fig_ladder_pt.png", dpi=170)

# 3. hit residual width by module type (clean = one cluster, not merged), lower+upper sensors, muons
rows = []
for sen in ("lower", "upper"):
    for k, v in P["mu"][f"{sen}_residuals"].items():
        rows.append((sen, k, v))
types = {}
for sen, k, v in rows:
    tn, L_, ty = k.split()[0], k.split()[1], k.split()[2]
    types.setdefault((tn, ty), []).append((v["clean"]["s68_um"], v["stated_sigma_um"], v["all"]["tail_gt_100um"]))
keys = [("barrel", "PS-p"), ("barrel", "PS-s"), ("barrel", "2S"), ("endcap", "PS-p"), ("endcap", "PS-s"), ("endcap", "2S")]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), layout="constrained")
x = np.arange(len(keys))
ax[0].bar(x - 0.2, [np.mean([a[1] for a in types[k]]) for k in keys], 0.4, color=OI[4], label=r"stated: pitch/$\sqrt{12}$")
ax[0].bar(x + 0.2, [np.mean([a[0] for a in types[k]]) for k in keys], 0.4, color=OI[0], label="measured: 1σ of reco − simhit")
ax[0].set_xticks(x); ax[0].set_xticklabels([f"{a}\n{b}" for a, b in keys]); ax[0].set_ylabel(r"precise-axis 1σ [$\mu$m]"); ax[0].set_ylim(0, 40); ax[0].legend(frameon=False, fontsize=9)
ax[0].set_title("Precise axis: single-cluster hits")
ax[1].bar(x, [100 * np.mean([a[2] for a in types[k]]) for k in keys], color=OI[1])
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{a}\n{b}" for a, b in keys]); ax[1].set_ylabel("hits with |reco − simhit| > 100 µm [%]")
ax[1].set_title("Outlier hits (first linked cluster)")
# coarse axis
cr = {"PS-p": ([], 1e1), "PS-s": ([], 1e1), "2S": ([], 1e1)}
cs = {}
for sen, k, v in rows:
    ty = k.split()[2]
    cs.setdefault(ty, []).append((v["clean"]["coarse_s68_cm"], v["stated_coarse_cm"]))
names = ["PS-p (macro-pixel)", "PS-s (strip)", "2S"]
ax[2].bar(np.arange(3) - 0.2, [np.mean([a[1] for a in cs[t]]) * (10 if t == "PS-p" else 1) for t in ("PS-p", "PS-s", "2S")], 0.4, color=OI[4], label="stated: length/√12")
ax[2].bar(np.arange(3) + 0.2, [np.mean([a[0] for a in cs[t]]) * (10 if t == "PS-p" else 1) for t in ("PS-p", "PS-s", "2S")], 0.4, color=OI[0], label="measured 1σ")
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["PS-p\n[mm]", "PS-s\n[cm]", "2S\n[cm]"]); ax[2].set_ylabel("along-strip 1σ [mm for PS-p, cm otherwise]")
ax[2].set_title("Along-strip axis: uniform over the strip length"); ax[2].legend(frameon=False, fontsize=9)
fig.savefig(HERE / "fig_hit_widths.png", dpi=170)

# 4. rates vs pT
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), layout="constrained")
gk = [f"pT {g}" for g in ("<5", "5-30", "30-65", "65-100", "100-135", ">=135")]
for s, col, ls, nm in (("lower", OI[0], "-", "lower sensor"), ("upper", OI[1], "-", "upper sensor")):
    ax[0].plot(range(6), [100 * P["mu"][s][g]["multi"] for g in gk], ls, marker="o", color=col, lw=2, label=nm)
    ax[1].plot(range(6), [100 * P["mu"][s][g]["wrong_first"] for g in gk], ls, marker="o", color=col, lw=2, label=nm)
ax[0].set_ylabel("simhits with > 1 cluster [%]"); ax[0].set_title("Several clusters per simhit (muon gun)")
ax[1].set_ylabel("first linked cluster is not the nearest [%]"); ax[1].set_title("Wrong first cluster (muon gun)")
for a in ax[:2]:
    a.set_ylim(0, None); a.legend(frameon=False)
for s, col, nm in (("lower", OI[0], "lower"), ("upper", OI[1], "upper")):
    ax[2].plot(range(6), [100 * P["mu"][s][g]["merged_first"] for g in gk], "-", marker="o", color=col, lw=2, label=f"muon gun, {nm}")
    ax[2].plot(range(3), [100 * P["tt"][s][g]["merged_first"] for g in gk[:3]], "--", marker="s", color=col, lw=2, label=f"ttbar PU200, {nm}")
ax[2].set_ylabel("first cluster also holds another track's simhit [%]"); ax[2].set_title("Merged clusters"); ax[2].legend(frameon=False, fontsize=9)
for a in ax:
    a.set_xticks(range(6)); a.set_xticklabels(["<5", "5-30", "30-65", "65-100", "100-135", "≥135"]); a.set_xlabel(r"true $p_T$ [GeV]")
fig.savefig(HERE / "fig_rates_pt.png", dpi=170)

# 5. z / eta information from the module classes
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
cl = ["no PS-p", "no PS-s", "no 2S"]
for a, (t, lab) in zip(ax, (("z0", r"$z_0$"), ("eta", r"$\eta$"))):
    w = 0.27
    for j, (reg, col) in enumerate((("barrel", OI[0]), ("|eta| 0.9-1.5", OI[1]), ("|eta| >= 1.5", OI[2]))):
        a.bar(np.arange(len(cl)) + (j - 1) * w, [100 * I[reg][t][c]["share_lost"] for c in cl], w, color=col, label=reg.replace("|eta|", r"$|\eta|$").replace(">=", "≥") if reg != "barrel" else r"barrel $|\eta|<0.9$")
    a.set_xticks(range(len(cl))); a.set_xticklabels(["PS macro-pixel\n(1.5 mm)", "PS strip\n(2.35 cm)", "2S\n(5.0 cm)"], fontsize=9); a.set_ylim(-5, 105)
    a.set_ylabel(f"share of {lab} information lost [%]"); a.set_title(f"{lab}: along-strip information of one sensor class removed")
ax[0].legend(frameon=False, fontsize=9)
fig.savefig(HERE / "fig_zinfo.png", dpi=170)
print("ok")
