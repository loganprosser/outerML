"""manual-gigafitter: results_seeds.json + learn_fig.json + explain.json -> plots/size.pdf, plots/nn3.pdf, plots/nn1.pdf, plots/nn2.pdf (summary.tex figures, 6.4 in wide)
size: 1 sigma against net size for NN2, NN3 alone and all three (mean and min-max over 5 seeds), pT 0-30 GeV and >= 135 GeV, all |eta|; plain fit (+- bootstrap s.e.) and one deck net as lines
nn3:  median correction of NN3 and of the deck nets in bins of the variable they depend on most, with minus the median plain-fit error
nn1:  error scale NN1 puts on the stated hit error (across the strips) per hit class, against measured / stated (reco - sim hit), both relative to their
      median over all hits (a common factor does not move a weighted fit)
nn2:  error scale NN2 puts on each hit (across the strips) by its position along the track, pT 0-30 GeV and >= 135 GeV"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "results_seeds.json"))
G, PLAIN = S["groups"], S["plain"]
PAR = ("d0", "z0", "phi", "pt", "eta")
LAB = dict(z0=r"$z_0$ [mm]", phi=r"$\phi$ [mrad]", pt=r"$p_T$ [% of $p_T$]", eta=r"$\eta$ [$10^{-4}$]", d0=r"$d_0$ [$\mu$m]")
BINS = ("0-30", ">=135")
BLAB = {"0-30": r"$p_T <$ 30 GeV", ">=135": r"$p_T \geq 135$ GeV"}
COL = {"2": "#1b9e77", "3": "#7570b3", "123": "#e7298a"}
MK = dict(z0="o", phi="s", pt="^", eta="D", d0="v")
(HERE / "plots").mkdir(exist_ok=True)


def size_key(h):
    return {"0": 0, "256x256x256": 2048}.get(h, int(h.split("x")[0]))


def size():
    """seed mean over 5 seeds, bars = min-max over seeds; band = plain fit +- 1 bootstrap standard error; dashed = mean of the 10 single deck nets"""
    fig, axs = plt.subplots(5, 2, figsize=(6.4, 6.4), sharex=True)
    for i, t in enumerate(PAR):
        for j, b in enumerate(BINS):
            ax, key = axs[i, j], f"{t}|all|{b}"
            p, se = PLAIN["s68"][key], PLAIN["s68_boot_se"][key]
            ax.axhspan(p - se, p + se, color="k", alpha=0.12, lw=0)
            ax.axhline(p, color="k", lw=1, label=r"plain fit ($\pm$1 stat. s.e.)")
            ax.axhline(G["deck5"]["across"]["s68_mean"][key], color="0.45", lw=1, ls="--", label="deck Step 5, one net")
            for k, (c, lab) in enumerate((("2", "NN2 alone"), ("3", "NN3 alone"), ("123", "all three"))):
                pts = sorted((size_key(n.split("|")[1]), G[n]["across"]) for n in G if n.startswith(c + "|") and n.split("|")[2] in ("0.003", "0.001"))
                if not pts:
                    continue
                x = np.array([v for v, _ in pts], float)
                x = np.where(x > 0, x * 1.12 ** (k - 1), (k - 1) * 0.9)  # small offsets so the bars do not overlap
                y = np.array([a["s68_mean"][key] for _, a in pts])
                err = [y - [a["s68_min"][key] for _, a in pts], [a["s68_max"][key] for _, a in pts] - y]
                ax.errorbar(x, y, yerr=err, fmt="o-", color=COL[c], ms=2.5, lw=0.9, elinewidth=0.8, capsize=1.5, label=lab)
            ax.set_xscale("symlog", linthresh=8)
            ax.set_xticks([0, 8, 16, 64, 256, 2048], ["none", "8", "16", "64", "256", r"3$\times$256"])
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(BLAB[b], fontsize=9)
            if j == 0:
                ax.set_ylabel(r"1$\sigma$ " + LAB[t])
            if i == 4:
                ax.set_xlabel("hidden width")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(HERE / "plots" / "size.pdf")


def nn3():
    """learn_fig.json: median correction of NN3 (seed mean) and the deck nets (seed mean) in bins, against minus the median plain-fit error"""
    F = json.load(open(HERE / "learn_fig.json"))
    P = [("d0_vs_d0fit", "d0", r"fitted $d_0$ [mm]", "all tracks"), ("d0_vs_c", "d0", r"curvature $c$ [GeV$^{-1}$]", r"$|d_0^\mathrm{fit}| < 1.5$ mm"),
         ("phi_vs_c", "phi", r"curvature $c$ [GeV$^{-1}$]", r"$|d_0^\mathrm{fit}| < 1.5$ mm"), ("pt_vs_abseta", "pt", r"fitted $|\eta|$", "all tracks"),
         ("eta_vs_resn1", "eta", r"r$-$z residual of hit 1, $n_1$ [mm]", "all tracks"), ("z0_vs_resn1", "z0", r"r$-$z residual of hit 1, $n_1$ [mm]", "all tracks (prompt)")]
    fig, axs = plt.subplots(2, 3, figsize=(6.4, 4.2))
    for ax, (k, t, xl, sel), tag in zip(axs.flat, P, "abcdef"):
        d = F[k]
        ax.fill_between(d["x"], d["nn3_lo"], d["nn3_hi"], color=COL["3"], alpha=0.15, lw=0)
        ax.plot(d["x"], d["nn3"], "o-", color=COL["3"], ms=2.5, lw=1, label=f"NN3 alone ({len(F['seeds'][t]['nn3'])} seeds)")
        ax.plot(d["x"], d["deck"], "s-", color="#d95f02", ms=2.5, lw=1, label=f"deck Step 5 ({F['seeds'][t]['deck']} seeds)")
        ax.plot(d["x"], d["ideal"], "k--", lw=1, label="$-$median plain-fit error")
        ax.axhline(0, color="k", lw=0.5)
        if k.endswith("resn1"):
            ax.set_xscale("symlog", linthresh=1)
            ax.axvspan(-1, 1, color="0.9", lw=0)
        ax.set_xlabel(xl)
        ax.set_ylabel("correction " + LAB[t])
        ax.set_title(f"({tag}) {LAB[t].split(' [')[0]}, {sel}")
        ax.grid(alpha=0.25)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE / "plots" / "nn3.pdf")


def learned():
    X = json.load(open(HERE / "explain.json"))
    meas = X["hits_measured_over_stated"]
    cls = [c for c in ("PS|barrel flat", "PS|barrel tilted", "PS|disk", "2S|barrel flat", "2S|disk") if c in meas]
    cl_lab = [c.replace("|", " ").replace("barrel ", "barrel\n") for c in cls]
    fig, a1 = plt.subplots(figsize=(6.4, 2.5))
    a1.bar(range(len(cls)), [meas[c]["across"] / meas["all"]["across"] for c in cls], color="0.85", label="measured / stated (reco $-$ sim hit)")
    for k, t in enumerate(PAR):
        if X[t]["nn1"]:
            n1 = X[t]["nn1"]
            a1.plot(np.arange(len(cls)) + (k - 2) * 0.12, [n1.get(c, {}).get("scale_across", np.nan) / n1["all"]["scale_across"] for c in cls], MK[t], ms=4,
                    label=f"NN1 trained for {LAB[t].split(' [')[0]}")
    a1.axhline(1, color="k", lw=0.6)
    a1.set_xticks(range(len(cls)), cl_lab)
    a1.set_ylabel("error across the strips\n/ its median over all hits")
    a1.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    a1.set_ylim(0, 1.8)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "nn1.pdf")
    fig, (a2, a3) = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    for ax, b, tag in ((a2, "0-30", "a"), (a3, ">=135", "b")):
        for t in PAR:
            if X[t]["nn2"]:
                ax.plot(range(1, 7), [v["across"] for v in X[t]["nn2"]["by_hit"][b]], MK[t] + "-", ms=3.5, lw=1, label=LAB[t].split(" [")[0])
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xlabel("hit along the track (1 = innermost)")
        ax.set_title(f"({tag}) {BLAB[b]}")
        ax.grid(alpha=0.25)
    a2.set_ylabel("scale on the stated hit error\n(across the strips)")
    a3.legend(title="net trained for", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "nn2.pdf")


if __name__ == "__main__":
    size()
    nn3()
    if (HERE / "explain.json").exists():
        learned()
