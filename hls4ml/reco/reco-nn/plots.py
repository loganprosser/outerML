"""reco-nn figures from results.json (run on the Mac or the cluster).  figs/gain_vs_pt.png, figs/size_scan.png, figs/res_vs_pt.png"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "results.json"))
T5 = ["d0", "z0", "phi", "pt", "eta"]
LAB = dict(d0="$d_0$ [$\\mu$m]", z0="$z_0$ [$\\mu$m]", phi="$\\phi$ [mrad]", pt="$p_T$ [%]", eta="$\\eta$ [$10^{-4}$]")
PTG = ["pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf"]
PTX = ["0-30", "30-65", "65-100", "100-135", "$\\geq$135"]
SETN = {"fit": "fit outputs only", "fit+sum": "+ 15 per-track hit summaries", "fit+res": "+ per-hit residuals (no new features)", "fit+feat": "+ hit characteristics (no residuals)", "all": "+ residuals + hit characteristics"}
COL = {"fit": "#7f7f7f", "fit+sum": "#9467bd", "fit+res": "#1f77b4", "fit+feat": "#2ca02c", "all": "#d62728"}
FIT = "fit + LUT (class errors, FPGA view)"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
SIZES = [s for s in ("8x8", "16x16", "32x32", "256x128") if s in R["nets"]]
(HERE / "figs").mkdir(exist_ok=True)


def net(size, s, t, g):
    return R["nets"][size][s][t]["mean3"][g]


def base(t, g, k=FIT):
    return R["baselines"][t][k][g]


# 1. gain vs pT at 16x16
size = "16x16" if "16x16" in R["nets"] else SIZES[0]
fig, ax = plt.subplots(1, 5, figsize=(16, 3.3), sharey=True)
for a, t in zip(ax, T5):
    for s in ("fit", "fit+sum", "fit+res", "all"):
        a.plot(range(5), [net(size, s, t, g) / base(t, g) for g in PTG], "o-", color=COL[s], label=SETN[s])
    a.plot(range(5), [base(t, g, "Cramer-Rao, class errors + scattering (new)") / base(t, g) for g in PTG], "k--", label="Cramer-Rao limit (class errors + scattering)")
    a.axhline(1, color="k", lw=0.8)
    a.axhspan(0.993, 1.007, color="k", alpha=0.08)
    a.set_xticks(range(5)); a.set_xticklabels(PTX); a.set_xlabel("true $p_T$ [GeV]"); a.set_title(LAB[t])
ax[0].set_ylabel(f"1$\\sigma$ resolution of the {size} net / fit + LUT")
ax[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(HERE / "figs" / "gain_vs_pt.png", dpi=160); plt.close(fig)

# 2. size scan (all tracks), ratio to fit + LUT
dsp = {s: R["nets"][s]["all"]["d0"]["dsp"] for s in SIZES}
fig, ax = plt.subplots(1, 5, figsize=(16, 3.3), sharey=True)
for a, t in zip(ax, T5):
    for s in ("fit", "fit+sum", "fit+res", "fit+feat", "all"):
        a.plot(range(len(SIZES)), [net(z, s, t, "all") / base(t, "all") for z in SIZES], "o-", color=COL[s], label=SETN[s])
    a.axhline(1, color="k", lw=0.8)
    a.axhline(base(t, "all", "Cramer-Rao, class errors + scattering (new)") / base(t, "all"), color="k", ls="--", lw=1)
    a.set_xticks(range(len(SIZES))); a.set_xticklabels([f"{z}\n{dsp[z]} DSP" for z in SIZES], fontsize=8); a.set_title(LAB[t])
ax[0].set_ylabel("1$\\sigma$ resolution, all tracks / fit + LUT")
ax[0].legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(HERE / "figs" / "size_scan.png", dpi=160); plt.close(fig)

# 3. resolution vs pT: fit + LUT, best net, limits
fig, ax = plt.subplots(1, 5, figsize=(16, 3.3))
for a, t in zip(ax, T5):
    a.plot(range(5), [base(t, g, "fit + LUT (stated errors)") for g in PTG], "s-", color="#bbbbbb", label="fit + LUT, stated errors")
    a.plot(range(5), [base(t, g) for g in PTG], "o-", color="#1f77b4", label="fit + LUT, class errors")
    a.plot(range(5), [net(size, "all", t, g) for g in PTG], "o-", color="#d62728", label=f"{size} net, all inputs")
    if SIZES[-1] != size:
        a.plot(range(5), [net(SIZES[-1], "all", t, g) for g in PTG], "^--", color="#ff7f0e", label=f"{SIZES[-1]} net (ceiling)")
    a.plot(range(5), [base(t, g, "Cramer-Rao, class errors + scattering (new)") for g in PTG], "k--", label="Cramer-Rao (new)")
    a.plot(range(5), [base(t, g, "sim-hit nets (old deck)") for g in PTG], "k:", label="sim-hit nets")
    a.set_yscale("log"); a.set_xticks(range(5)); a.set_xticklabels(PTX); a.set_xlabel("true $p_T$ [GeV]"); a.set_title(LAB[t])
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(HERE / "figs" / "res_vs_pt.png", dpi=160); plt.close(fig)
print("figs written", SIZES)
