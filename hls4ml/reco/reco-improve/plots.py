"""Figures of the reco-improve study, from results.json (evaluate.py) and scan.json (beam_scan.py):
  ladder : muon test tracks, 1 sigma resolution per parameter of the robust fit with each cluster choice + the lookup table, the FPGA
           recipe, and the resolution the hit errors predict; all tracks and barrel
  pulls  : error / predicted sigma (1 sigma width) of the robust fit, chosen clusters, per region; muons and ttbar
  ttbar  : ttbar PU200 (odd pp interactions): the weighted fit, + multiple scattering (G), + the beam line where it fits, + table
Writes plots/{ladder,pulls,ttbar}.{png,pdf} and tables/{muon,beam,ttbar}.tex (rows for summary.tex).
Run on lnx4555 (or anywhere with matplotlib) from this directory:  python plots.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
S = json.loads((HERE / "scan.json").read_text())
T = ("d0", "z0", "phi", "pt", "eta")
SAMPLE = dict(d0="test_disp", z0="test_prompt", phi="test_disp", pt="test_disp", eta="test_disp")
NAME = dict(d0=(r"$d_0$", "µm"), z0=(r"$z_0$", "mm"), phi=(r"$\phi$", "mrad"), pt=(r"$p_T$", "%"), eta=(r"$\eta$", r"$10^{-4}$"))
SCALE = dict(z0=1e-3)  # um -> mm
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#a3a39c", "#2b2b29", "#6b6b66", "#e6e6e2"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    (HERE / "plots").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / "plots" / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def ladder():
    rows = [("first cluster (reco study)", "R2 first + LUT"), ("cluster chosen by fit χ²", "R2 chosen + LUT"),
            ("perfect cluster choice", "R2 oracle + LUT"), ("FPGA recipe, chosen cluster", "FPGA chosen + LUT"),
            ("expected from the hit errors", None)]
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.9), sharey=True, constrained_layout=True)
    for ax, t in zip(axes, T):
        k, f = SAMPLE[t], SCALE.get(t, 1.0)
        val = lambda v, reg: (R["mu"][k][v][t][reg] if v else R["floor"][k]["R2 chosen"][t][reg]["expected"]) * f
        y = np.arange(len(rows))[::-1]
        for reg, col, mk in (("all", BLUE, "o"), ("barrel", ORANGE, "D")):
            x = [val(v, reg) for _, v in rows]
            ax.plot(x, y, mk, color=col, ms=6, label="all tracks" if reg == "all" else "barrel |η| < 0.9", zorder=3)
            if reg == "all":
                for xi, yi in zip(x, y):
                    ax.annotate(f"{xi:.3g}", (xi, yi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_yticks(y, [r for r, _ in rows])
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        lo, hi = ax.get_xlim()
        ax.set_xlim(0, hi * 1.08)
        ax.set_xlabel(f"1σ resolution [{NAME[t][1]}]")
        ff = R["mu"][k]["FastFit"][t]["all"] * f
        ax.set_title(f"{NAME[t][0]}  (FastFit {ff:.3g})", fontsize=9)
    axes[0].legend(loc="lower left", frameon=False, fontsize=7.5, bbox_to_anchor=(-1.15, -0.32))
    fig.suptitle("Muon test tracks: robust hit-error-weighted fit on both sensors + lookup table (0 DSP)", fontsize=10)
    save(fig, "ladder")


def pulls():
    regs = ["all", "barrel", "endcap", "pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf"]
    lab = ["all", "barrel", "endcap", "pT 0–30", "30–65", "65–100", "100–135", "≥ 135 GeV"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axes[0]
    x = np.arange(len(regs))
    for i, (t, mk) in enumerate(zip(T, "osD^v")):
        p = [R["floor"][SAMPLE[t]]["R2 chosen"][t][r]["pull"] for r in regs]
        ax.plot(x + (i - 2) * 0.08, p, mk, color=INK, mfc="white" if i % 2 else INK, ms=5, label=NAME[t][0])
    ax.axhline(1, color=BLUE, lw=1)
    ax.set_xticks(x, lab)
    ax.set_ylim(0, 2.6)
    ax.set_ylabel("error / predicted σ (1σ width)")
    ax.set_title("Muons: robust fit, chosen clusters", fontsize=9)
    ax.legend(ncol=5, frameon=False, fontsize=7.5, loc="lower left")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax = axes[1]
    regs = ["all", "barrel", "endcap", "muons", "pions", "electrons"]
    x = np.arange(len(regs))
    for i, (t, mk) in enumerate(zip(T, "osD^v")):
        p = [R["floor"]["tt"]["R2 chosen"][t][r]["pull"] for r in regs]
        ax.plot(x + (i - 2) * 0.08, p, mk, color=INK, mfc="white" if i % 2 else INK, ms=5)
    ax.axhline(1, color=BLUE, lw=1)
    ax.set_yscale("log")
    ax.set_xticks(x, regs)
    ax.set_title("ttbar PU200 (median pT 2.5 GeV)", fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.7)
    fig.suptitle("Is the fit as good as its hit errors allow? Width 1: yes. Above 1: something the error model leaves out "
                 "(multiple scattering at low pT)", fontsize=9.5)
    save(fig, "pulls")


def ttbar():
    rows = [("weighted fit (W)", "W", GRAY), ("+ multiple scattering (G)", "G", ORANGE),
            ("G + beam line where it fits", "G + beam k=0 if it fits", BLUE),
            ("+ lookup table (ttbar)", "G + beam k=0 if it fits + ttbar LUT", INK)]
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.6), constrained_layout=True)
    for ax, t in zip(axes, T):
        f = SCALE.get(t, 1.0)
        v = [S["tt"][k][t]["odd all"] * f for _, k, _ in rows]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, v, color=[c for *_, c in rows], height=0.66)
        for yi, vi in zip(y, v):
            ax.text(vi, yi, f" {vi:.3g}", va="center", fontsize=7.5)
        ax.set_yticks(y, [r for r, *_ in rows] if t == "d0" else [])
        ax.set_xlim(0, max(v) * 1.3)
        ax.set_xlabel(f"1σ resolution [{NAME[t][1]}]")
        ax.set_title(NAME[t][0], fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.7)
    fig.suptitle("ttbar PU200, tracks of odd pp interactions (choices made on the even ones); robust fit on clusters chosen by χ²",
                 fontsize=9.5)
    save(fig, "ttbar")


def tables():
    """tables/{muon,beam,ttbar}.tex: rows 'label & 5 x all (barrel) \\\\' for summary.tex"""
    fmt = dict(d0="{:.0f}", z0="{:.2f}", phi="{:.3f}", pt="{:.2f}", eta="{:.1f}")
    cell = lambda t, a, b: (fmt[t] + " ({})").format(a * SCALE.get(t, 1.0), fmt[t].format(b * SCALE.get(t, 1.0)))
    row = lambda lab, get: lab + " & " + " & ".join(cell(t, *get(t)) for t in T) + r" \\"
    mu = lambda v, k=None: (lambda t: [R["mu"][k or SAMPLE[t]][v][t][r] for r in ("all", "barrel")])
    exp = lambda t: [R["floor"][SAMPLE[t]]["R2 chosen"][t][r]["expected"] for r in ("all", "barrel")]
    (HERE / "tables").mkdir(exist_ok=True)
    rows = [("FastFit (equal weights, lower sensor)", "FastFit"), ("W: weighted, both sensors, first cluster", "W2 first"),
            ("R2: W + one hit removal (reco study)", "R2 first"), ("R2 + table (reco study's recommendation)", "R2 first + LUT"),
            (r"R2, cluster chosen by fit $\chi^2$, + table", "R2 chosen + LUT"), ("R2, perfect cluster choice, + table", "R2 oracle + LUT"),
            ("FPGA recipe, first cluster, + table", "FPGA first + LUT"), ("FPGA recipe, chosen cluster, + table", "FPGA chosen + LUT")]
    lines = [row(lab, mu(v)) for lab, v in rows] + [r"\midrule", row(r"expected from the hit errors (R2, chosen)", exp)]
    (HERE / "tables" / "muon.tex").write_text("\n".join(lines) + "\n")
    beam = [("prompt", "R2 chosen + LUT", "R2, chosen cluster, + table"), ("prompt", "R2 chosen + beam", "+ beam line, always"),
            ("prompt", "R2 chosen, beam if it fits + LUT", "+ beam line where it fits, + table"),
            ("disp", "R2 chosen + LUT", "R2, chosen cluster, + table"), ("disp", "R2 chosen, beam if it fits + LUT", "+ beam line where it fits, + table")]
    lines = [row(("prompt: " if s == "prompt" else r"$\pm$2\,mm: ") + lab, mu(v, f"test_{s}")) for s, v, lab in beam]
    (HERE / "tables" / "beam.tex").write_text("\n".join(lines[:3] + [r"\midrule"] + lines[3:]) + "\n")
    tt = [("W (R2, chosen cluster)", "W"), ("G: W + multiple scattering", "G"), (r"W + beam line (10\,\textmu m), always", "W + beam k=0"),
          ("G + beam line where it fits", "G + beam k=0 if it fits"), ("+ table (even interactions)", "G + beam k=0 if it fits + ttbar LUT")]
    lines = [row(lab, lambda t, v=v: [S["tt"][v][t][r] for r in ("odd all", "odd barrel")]) for lab, v in tt]
    (HERE / "tables" / "ttbar.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ladder()
    pulls()
    ttbar()
    tables()
