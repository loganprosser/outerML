"""manual-gigafitter: results.json + explain.json -> plots/place.pdf, plots/size.pdf, plots/learned.pdf (run on the cluster: run.sh make_figs.py)
place: 1 sigma per placement (16x16, best seed, + LUT) at 2-5 GeV and >= 135 GeV, all |eta|, error bar = seed range; improved KF + LUT and Cramer-Rao limit as lines
size:  1 sigma against net size for NN3 alone and all three; same reference lines
learned: (a) error scale NN1 puts on the stated stub errors (across the strips) per stub class, against measured / stated (kf-limit); (b) NN2 scattering scale per pT bin"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "results.json"))
PAR = ("z0", "phi", "pt", "eta", "d0")
LAB = dict(z0=r"$z_0$ [mm]", phi=r"$\phi$ [mrad]", pt=r"$p_T$ [% of $p_T$]", eta=r"$\eta$ [$10^{-4}$]", d0=r"$d_0$ [$\mu$m]")
BINS = ("2-5", ">=135")
BLAB = {"2-5": r"$p_T$ 2-5 GeV", ">=135": r"$p_T \geq 135$ GeV"}
PLACE = [("0", "none"), ("1", "NN1"), ("2", "NN2"), ("2w", "NN2 scales"), ("3", "NN3"), ("12", "1+2"), ("13", "1+3"), ("23", "2+3"), ("123", "1+2+3")]
COL = {"1": "#1b9e77", "2": "#d95f02", "3": "#7570b3", "123": "#e7298a"}
REF = R["ref"]
(HERE / "plots").mkdir(exist_ok=True)


def val(name, t, b, reg="all"):
    return R["rows"].get(name, {}).get(f"{t}|{reg}|{b}", np.nan)


def lim(t, b, reg="all"):
    return R["limit"].get(f"{t}|{reg}|{b}", {}).get("L4m", np.nan)


def refs(ax, t, b):
    ax.axhline(val(REF, t, b), color="k", lw=1, label="improved KF + LUT")
    ax.axhline(lim(t, b), color="0.5", lw=1, ls="--", label="Cramér-Rao limit")


def place():
    fig, axs = plt.subplots(2, 5, figsize=(11, 4.2))
    for j, t in enumerate(PAR):
        for i, b in enumerate(BINS):
            ax = axs[i, j]
            refs(ax, t, b)
            for k, (c, lab) in enumerate(PLACE[1:]):
                n = f"{c}|16x16|0.003"
                y = val(n, t, b)
                ax.plot(k, y, "o", color=COL.get(c, "0.3"), ms=4)
            ax.set_xticks(range(len(PLACE) - 1), [lab for _, lab in PLACE[1:]], rotation=60, fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_title(f"{LAB[t]}, {BLAB[b]}", fontsize=8)
    axs[0, 0].legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "place.pdf")


def size_key(h):
    return {"0": 0, "256x256x256": 2048}.get(h, int(h.split("x")[0]))


def size():
    fig, axs = plt.subplots(2, 5, figsize=(11, 3.4))
    for j, t in enumerate(PAR):
        for i, b in enumerate(BINS):
            ax = axs[i, j]
            refs(ax, t, b)
            for c, lab in (("3", "NN3 alone"), ("123", "all three")):
                pts = sorted((size_key(n.split("|")[1]), val(n, t, b)) for n in R["rows"] if n.startswith(c + "|") and n.split("|")[2] in ("0.003", "0.001"))
                pts = [p for p in pts if np.isfinite(p[1])]
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, "o-", color=COL[c], ms=3, lw=1, label=lab)
            ax.set_xscale("symlog", linthresh=8)
            ax.set_xticks([0, 8, 16, 64, 256, 2048], ["lin", "8", "16", "64", "256", r"3$\times$256"], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_title(f"{LAB[t]}, {BLAB[b]}", fontsize=8)
            if i == 1:
                ax.set_xlabel("hidden width", fontsize=7, labelpad=1)
    axs[0, 0].legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "size.pdf")


def learned():
    """(a) NN1: scale on the stated error across the strips per stub class; (b) NN2: scale on the scattering width per pT bin"""
    X = json.load(open(HERE / "explain.json"))
    cls = ["PS|barrel flat", "PS|barrel tilted", "PS|disk", "2S|barrel flat", "2S|disk"]
    cl_lab = ["PS barrel\nflat", "PS barrel\ntilted", "PS disk", "2S barrel\nflat", "2S disk"]
    mk = dict(z0="o", phi="s", pt="^", eta="D", d0="v")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 2.15))
    meas = [X["z0"]["nn1"][f"lower|{c}"]["measured_over_stated"] for c in cls]
    a1.bar(range(len(cls)), meas, color="0.85", label="measured / stated (kf-limit, $p_T>100$ GeV)")
    for k, t in enumerate(PAR):
        y = [X[t]["nn1"].get(f"lower|{c}", {}).get("scale_u", np.nan) for c in cls]
        a1.plot(np.arange(len(cls)) + (k - 2) * 0.12, y, mk[t], ms=4, label=f"NN1 trained for {LAB[t].split(' [')[0]}")
    a1.axhline(1, color="k", lw=0.6)
    a1.set_xticks(range(len(cls)), cl_lab, fontsize=7)
    a1.set_ylabel("scale on stated stub error\n(across the strips)", fontsize=7)
    a1.set_ylim(0, 3.9)
    a1.legend(fontsize=5.5, ncol=3, loc="upper left")
    a1.set_title("(a) NN1: error it assigns to each stub", fontsize=8)
    bins = list(X["z0"]["nn2"]["scat"])
    for t in PAR:
        a2.plot(range(len(bins)), [np.sqrt(X[t]["nn2"]["scat"][b]) for b in bins], mk[t] + "-", ms=4, lw=1, label=f"NN2 trained for {LAB[t].split(' [')[0]}")
    a2.axhline(1, color="k", lw=0.6)
    a2.set_xticks(range(len(bins)), bins, fontsize=7)
    a2.set_xlabel("$p_T$ [GeV]", fontsize=7)
    a2.set_ylabel("scale on Highland width", fontsize=7)
    a2.legend(fontsize=5.5, ncol=2)
    a2.set_title("(b) NN2: scattering it assigns, median per $p_T$ bin", fontsize=8)
    for a in (a1, a2):
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "learned.pdf")


if __name__ == "__main__":
    place()
    size()
    if (HERE / "explain.json").exists():
        learned()
