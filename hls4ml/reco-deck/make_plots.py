"""Plots and numbers for 'reco hits - fall26.pptx' (build_deck.py), in the style of hits-deck/make_plots.py.
Every number comes from a study that was checked by an independent re-computation (reco/verify-*):
  reco/reco-why        why reco hits are worse: rates, the hit ladder, z information per sensor class
  reco/reco-hitmodel   per-class (width parity) hit errors, Cramer-Rao limit with them (crlb_summary.json, cls+fpga, ms)
  reco/reco-nn         nets on top of the fit (results.json: 3-seed means; test_errors.npz: per-track errors)
  reco/reco-limits     old nets and FastFit on reco hits, sim-hit nets (limits.json)
  reco/l1-vs-offline/gun17   official L1 tracks vs our fit on stubs and offline clusters (CMSSW 17_0_0 muon gun), cluster widths
1 sigma resolution = (P84.13 - P15.87) / 2 of (estimate - truth). Units: d0 um, z0 um (shown in mm), phi mrad, pT % of the true pT,
eta 1e-4. 12,126 muon-gun test tracks; d0, phi, pT, eta on the +-2 mm displaced copies, z0 on the prompt copies.
Writes plots/*.png and plots/numbers.json.

Run (any python with numpy + matplotlib; formulas need pdflatex and pymupdf):
  python hls4ml/reco-deck/make_plots.py      # from outerML
"""
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE.parent / "reco"
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
T5 = ("d0", "z0", "phi", "pt", "eta")
SET = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
GROUPS = ("all", "barrel", "pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf")
PTG = GROUPS[2:]
PT_LABELS = ("0-30", "30-65", "65-100", "100-135", "≥135")
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
LABEL = dict(d0="d0 [µm]", z0="z0 [mm]", phi="φ [mrad]", pt="pT [% of true pT]", eta="η [10⁻⁴]")
SCALE = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)  # z0 shown in mm
C = dict(sim="0.65", old="#CC79A7", ours="#0072B2", net="#009E73", limit="0.1", stub="#E69F00", off="#D55E00")
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
load = lambda p: json.loads((R / p).read_text())
NUM = {}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle=":", color="0.68")
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=240)
    plt.close(fig)


def latex_png(name, tex, size=20):
    """typeset one formula (pdflatex standalone) -> transparent PNG"""
    import fitz  # pymupdf
    doc = (r"\documentclass[border=2pt]{standalone}\usepackage{amsmath,amssymb}\begin{document}"
           rf"\fontsize{{{size}}}{{{int(size * 1.2)}}}\selectfont ${tex}$\end{{document}}")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "f.tex").write_text(doc)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "f.tex"], cwd=d, check=True, capture_output=True)
        fitz.open(Path(d) / "f.pdf")[0].get_pixmap(dpi=600, alpha=True).save(PLOTS / name)


# ------------------------------------------------------------------ sources
LIM = load("reco-limits/limits.json")["mu"]                    # fastfit_reco, net_reco, net_sim, fit_reco (documented best before this round)
CR = load("reco-hitmodel/crlb_summary.json")["cls+fpga"]["ms"]  # Cramer-Rao limit: class errors + multiple scattering
NN = load("reco-nn/results.json")
BASE = NN["baselines"]
OURS = {p: BASE[p]["fit + LUT (class errors, FPGA view)"] for p in T5}
STATED = {p: BASE[p]["fit + LUT (stated errors)"] for p in T5}
NOLUT = {p: BASE[p]["fit (class errors, no LUT)"] for p in T5}
NET = {p: NN["nets"]["16x16"]["fit"][p]["mean3"] for p in T5}
ROW = dict(sim=lambda p: LIM[p]["net_sim"], old=lambda p: LIM[p]["net_reco"], ours=lambda p: OURS[p], net=lambda p: NET[p],
           limit=lambda p: CR[p])
NAME = dict(sim="old nets, sim hits", old="old nets retrained on reco hits", ours="new fit + LUT, reco hits",
            net="new fit + 16×16 net, reco hits", limit="Cramér-Rao limit, reco hits")
NUM["table"] = {k: {p: {g: f(p)[g] for g in GROUPS} for p in T5} for k, f in ROW.items()}
NUM["stated"] = {p: {g: STATED[p][g] for g in GROUPS} for p in T5}
NUM["nolut"] = {p: {g: NOLUT[p][g] for g in GROUPS} for p in T5}
NUM["fastfit_reco"] = {p: {g: LIM[p]["fastfit_reco"][g] for g in GROUPS} for p in T5}
NUM["limit_cal_ms"] = {p: LIM[p]["limit cal+ms"]["all"] for p in T5}
NUM["limit_stated_ms"] = {p: load("reco-hitmodel/crlb_summary.json")["stated"]["ms"][p]["all"] for p in T5}


def formulas():
    latex_png("f_sigma.png", r"\text{1}\sigma\ \text{resolution} = \tfrac{1}{2}\,\bigl(P_{84.13} - P_{15.87}\bigr)\ \text{of}\ "
                             r"(\hat{x} - x_{\text{true}})")
    latex_png("f_crlb.png", r"I = J^{\mathsf T}\, V^{-1} J,\qquad J_{ik} = \frac{\partial\, m_i}{\partial\, \theta_k},\qquad "
                            r"\sigma_k \;\geq\; \sqrt{\bigl(I^{-1}\bigr)_{kk}}")


def sigma_demo():
    """the new fit's d0 errors: the 16-84% band that defines the 1 sigma resolution"""
    E = np.load(R / "reco-nn/test_errors.npz")
    e = E["fit_lut|d0"]
    q16, q84 = np.percentile(e, [15.87, 84.13])
    NUM["sigma_demo"] = dict(q16=float(q16), q84=float(q84), sigma=s68(e), rms=float(np.sqrt(np.mean((e - e.mean()) ** 2))),
                             inside=float(np.mean((e > q16) & (e < q84))))
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
    for ax, lim, log in ((axs[0], 400, False), (axs[1], 3000, True)):
        ax.hist(e, bins=np.linspace(-lim, lim, 121), color=C["ours"], alpha=0.85)
        ax.axvspan(q16, q84, color="0.55", alpha=0.25, lw=0)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("d0 error: estimate − true d0 [µm]")
        ax.set_ylabel("tracks")
        if log:
            ax.set_yscale("log")
        style(ax)
    top = axs[0].get_ylim()[1]
    axs[0].set_ylim(0, top * 1.22)
    axs[0].annotate("", xy=(q84, top * 1.05), xytext=(q16, top * 1.05), arrowprops=dict(arrowstyle="<->", color="0.2", lw=1.4))
    axs[0].text(0, top * 1.08, f"central 68% of tracks: 2 × {NUM['sigma_demo']['sigma']:.1f} µm", ha="center", va="bottom", fontsize=12)
    fig.tight_layout()
    save(fig, "sigma_demo.png")


def gap():
    """old nets: sim hits vs the same nets retrained on reco hits, all tracks"""
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.6))
    NUM["gap"] = {}
    for ax, p in zip(axs, T5):
        v = [ROW["sim"](p)["all"] * SCALE[p], ROW["old"](p)["all"] * SCALE[p]]
        ax.bar([0, 1], v, color=[C["sim"], C["old"]], width=0.62)
        ax.set_ylim(0, max(v) * 1.45)
        for x, y in zip([0, 1], v):
            ax.text(x, y + 0.02 * max(v), f"{y:.3g}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1], ["sim\nhits", "reco\nhits"])
        ax.set_title(LABEL[p], fontsize=13)
        ax.text(0.5, 0.97, f"× {v[1] / v[0]:.1f}", transform=ax.transAxes, ha="center", va="top", fontsize=13, color=C["old"],
                bbox=dict(fc="white", ec="none", pad=1))
        style(ax)
        NUM["gap"][p] = v[1] / v[0]
    fig.tight_layout()
    save(fig, "gap.png")


def ladder():
    """one robust weighted fit, hits degraded one step at a time (reco-why)"""
    L = load("reco-why/ladder.json")["test"]
    steps = [("A", "exact sim hits", C["sim"]), ("B", "sim hits + Gaussian smear (stated errors)", C["sim"]),
             ("C1", "sim hits on the half-strip grid (ideal binary)", C["sim"]), ("R2 oracle", "real clusters: nearest to the sim hit", C["ours"]),
             ("R2 first", "real clusters: first linked", C["ours"]), ("R2 chosen", "real clusters: chosen by the fit's χ²", C["ours"])]
    NUM["ladder"] = {k: {p: {g: L[f"test_{SET[p]}"][k][p][g] for g in ("all", "barrel")} for p in T5} for k in L["test_disp"] if not k.startswith("_")}
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
    y = np.arange(len(steps))[::-1]
    for ax, p in zip(axs, ("d0", "z0")):
        v = np.array([NUM["ladder"][k][p]["all"] * SCALE[p] for k, _, _ in steps])
        ax.barh(y, v, color=[c for _, _, c in steps], height=0.62)
        for yi, vi in zip(y, v):
            ax.text(vi + 0.01 * v.max(), yi, f"{vi:.3g}", va="center", fontsize=12, fontweight="bold")
        ax.set_xlim(0, v.max() * 1.15)
        ax.set_xlabel(f"1σ resolution, {LABEL[p]}")
        style(ax, "x")
    axs[0].set_yticks(y, [s for _, s, _ in steps])
    fig.tight_layout()
    save(fig, "ladder.png")


def zinfo():
    """share of the z0 and eta information lost when one sensor class's along-strip measurement is removed (reco-why/info.json)"""
    I = load("reco-why/info.json")
    regs = (("barrel", "|η| < 0.9"), ("|eta| 0.9-1.5", "0.9 ≤ |η| < 1.5"), ("|eta| >= 1.5", "|η| ≥ 1.5"))
    cls = (("no PS-p", "PS macro-pixel (1.5 mm)", C["ours"]), ("no PS-s", "PS strip (2.35 cm)", C["stub"]), ("no 2S", "2S strip (5 cm)", C["sim"]))
    NUM["zinfo"] = {p: {r: {k: I[r][p][k]["share_lost"] for k, _, _ in cls} for r, _ in regs} for p in ("z0", "eta")}
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    x = np.arange(len(regs))
    for ax, p in zip(axs, ("z0", "eta")):
        for j, (k, lab, col) in enumerate(cls):
            v = np.array([100 * NUM["zinfo"][p][r][k] for r, _ in regs])
            ax.bar(x + (j - 1) * 0.26, v, width=0.24, color=col, label=lab)
            for xi, vi in zip(x + (j - 1) * 0.26, v):
                ax.text(xi, max(vi, 0) + 2, f"{0 if abs(vi) < 0.5 else vi:.0f}", ha="center", va="bottom", fontsize=11)
        ax.set_xticks(x, [s for _, s in regs])
        ax.set_ylim(0, 112)
        ax.set_title(f"{'z0' if p == 'z0' else 'η'} information lost [%]", fontsize=13)
        style(ax)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=12,
               title="along-strip measurement removed:", title_fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    save(fig, "zinfo.png")


def widths():
    """cluster width in the 17_0_0 muon gun: share of clusters and 1 sigma per width (gun17/width)"""
    W = json.loads((R / "l1-vs-offline/gun17/width/results_width.json").read_text())
    kinds = (("2S", "2S strip (90 µm)", C["sim"]), ("PS-p (macro-pixel)", "PS macro-pixel (100 µm)", C["ours"]),
             ("PS-s (strip)", "PS strip (100 µm)", C["stub"]))
    wl = ("w1", "w2", "w3", "w4", "w>=5")
    NUM["widths"] = {k: {"frac": W["width_fractions"][k]["all"][1:], "s68": [W["resolution_by_width"][f"{k} {w}"]["s68"] for w in wl],
                         "N": W["width_fractions"][k]["all"][0]} for k, _, _ in kinds}
    NUM["widths_2S_flat_endcap_w1"] = [W["width_fractions"]["2S"]["barrel flat"][1], W["width_fractions"]["2S"]["endcap"][1]]
    NUM["parity"] = W["parity"]
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.9))
    x = np.arange(len(wl))
    for j, (k, lab, col) in enumerate(kinds):
        f, s = 100 * np.array(NUM["widths"][k]["frac"]), np.array(NUM["widths"][k]["s68"])
        axs[0].bar(x + (j - 1) * 0.26, f, width=0.24, color=col, label=lab)
        axs[1].bar(x + (j - 1) * 0.26, s, width=0.24, color=col, label=lab)
    for xi in range(2):
        for j, (k, _, _) in enumerate(kinds):
            axs[0].text(xi + (j - 1) * 0.26, 100 * NUM["widths"][k]["frac"][xi] + 1.5, f"{100 * NUM['widths'][k]['frac'][xi]:.0f}",
                        ha="center", fontsize=10.5)
    axs[0].set_ylabel("share of clusters [%]")
    axs[1].set_yscale("log")
    axs[1].set_ylabel("1σ resolution across the strip [µm]")
    for v, ls in ((90 / np.sqrt(12), ":"), (100 / np.sqrt(12), "--")):
        axs[1].axhline(v, color="0.3", lw=1, ls=ls)
    axs[1].text(-0.45, 100 / np.sqrt(12) * 1.06, "pitch/√12 (100 µm, 90 µm)", ha="left", va="bottom", fontsize=11, color="0.3")
    for ax in axs:
        ax.set_xticks(x, ["1", "2", "3", "4", "≥5"])
        ax.set_xlabel("cluster width [strips]")
        style(ax)
    axs[0].legend(frameon=False, fontsize=11)
    fig.tight_layout()
    save(fig, "widths.png")


def l1():
    """official L1 tracks vs our fit on the same muons (gun17, free d0, pT >= 135 GeV, muons where every row has a fit)"""
    rep = module("gun17_report", R / "l1-vs-offline/gun17/fits/report.py")
    D = rep.load()
    c, im = 1, 0  # free mode: official extended tracks, our fit with free d0
    S = np.isfinite(D[f"off{c}_pt"])
    E = {"official": rep.off_err(D, c)}
    for v, name in enumerate(rep.ROWS[1:]):
        E[name] = rep.ours_err(D, D["res"][:, c if v >= 2 else 0, v, im], -1.0)
    common = S.copy()
    for e in E.values():
        common &= np.isfinite(e["z0"])
    order = (("official", "official L1 tracks"), ("(3) official stubs, raw positions", "our fit, same raw stubs"),
             ("(4) official stubs, corrected positions", "+ Lorentz-drift correction"), ("(5) (4) + bend pseudo-hit", "+ bend as a measurement"),
             ("(1) rechits, both sensors", "offline clusters, both sensors"))
    regs = (("barrel", np.abs(D["eta"]) < 0.9), ("endcap", np.abs(D["eta"]) >= 1.6))
    hi = D["pt"] >= 135
    NUM["l1"] = {r: {lab: {p: s68(E[k][p][common & m & hi]) for p in ("d0", "z0", "phi", "pt")} for k, lab in order} for r, m in regs}
    NUM["l1_n"] = {r: int((common & m & hi).sum()) for r, m in regs}
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
    cols = (C["stub"], C["stub"], C["ours"], C["ours"], C["off"])
    y = np.arange(len(order))[::-1]
    for ax, (r, _) in zip(axs, regs):
        v = np.array([NUM["l1"][r][lab]["d0"] for _, lab in order])
        ax.barh(y, v, color=cols, height=0.62)
        for yi, vi in zip(y, v):
            ax.text(vi + 2, yi, f"{vi:.0f}", va="center", fontsize=12, fontweight="bold")
        ax.set_xlim(0, 230)
        ax.set_xlabel("d0 1σ resolution [µm]")
        ax.set_title(f"{'barrel |η| < 0.9' if r == 'barrel' else 'endcap |η| ≥ 1.6'}, pT ≥ 135 GeV ({NUM['l1_n'][r]} muons)", fontsize=13)
        style(ax, "x")
    axs[0].set_yticks(y, [lab for _, lab in order])
    fig.tight_layout()
    save(fig, "l1.png")


def limit():
    """1 sigma per pT group: sim-hit nets, old nets on reco, new fit, Cramer-Rao limit"""
    plt.rcParams.update({"font.size": 12})
    fig, axs = plt.subplots(1, 5, figsize=(14, 3.9))
    x = np.arange(len(PTG))
    for ax, p in zip(axs, T5):
        for k, mk, ls in (("sim", "o", "-"), ("old", "s", "-"), ("ours", "D", "-"), ("limit", "", "--")):
            v = np.array([ROW[k](p)[g] for g in PTG]) * SCALE[p]
            ax.plot(x, v, marker=mk or None, ls=ls, color=C[k], lw=2 if k != "limit" else 1.6, ms=6, label=NAME[k])
        ax.set_yscale("log")
        ax.set_xticks(x, PT_LABELS, rotation=40, fontsize=10.5)
        ax.set_xlabel("pT [GeV]")
        ax.set_title(LABEL[p], fontsize=12.5)
        style(ax, "both")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "limit.png")


def steps():
    """d0, all tracks: each step of the pipeline (reco_all_by_variant of best_vs_sim.json and the new studies)"""
    B = load("best_vs_sim.json")["disp"]["param"]["d0"]["reco_all_by_variant"]
    rows = [("FastFit", B["FastFit"], C["sim"]), ("old nets, retrained", LIM["d0"]["net_reco"]["all"], C["old"]),
            ("robust fit, first clusters", B["R2 first"], C["ours"]), ("+ cluster chosen by χ²", B["R2 chosen"], C["ours"]),
            ("+ lookup table", STATED["d0"]["all"], C["ours"]), ("+ per-class hit errors", OURS["d0"]["all"], C["ours"]),
            ("table → 16×16 net", NET["d0"]["all"], C["net"])]
    NUM["steps"] = {k: v for k, v, _ in rows}
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(12, 4.1))
    y = np.arange(len(rows))[::-1]
    v = np.array([r[1] for r in rows])
    ax.barh(y, v, color=[r[2] for r in rows], height=0.62)
    for yi, vi in zip(y, v):
        ax.text(vi + 4, yi, f"{vi:.1f}", va="center", fontsize=12, fontweight="bold")
    ax.axvline(CR["d0"]["all"], color=C["limit"], ls="--", lw=1.5)
    ax.set_ylim(-1.2, len(rows) - 0.5)
    ax.text(CR["d0"]["all"] + 4, -0.85, f"Cramér-Rao limit {CR['d0']['all']:.1f} µm", fontsize=12, va="center")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 430)
    ax.set_xlabel("d0 1σ resolution, reco hits, all tracks [µm]")
    style(ax, "x")
    fig.tight_layout()
    save(fig, "steps.png")


def classes():
    """measured hit error per width-parity class vs the stated pitch/sqrt12 (reco-hitmodel/class_table.json, rms within +-100 um;
    PS rows: the macro-pixel sensor, the strip sensor agrees within 1 um)"""
    T = load("reco-hitmodel/class_table.json")
    groups = (("2S", "barrel flat", "2S barrel"), ("PS-p", "barrel flat", "PS barrel, flat"), ("PS-p", "barrel tilted", "PS barrel, tilted"),
              ("2S", "endcap", "2S endcap"), ("PS-p", "endcap", "PS endcap"))
    rows = {}
    for r in T.values():
        for kind, geo, lab in groups:
            if r["kind"].split(" ")[0] == kind and r["geometry"] == geo:
                rows.setdefault(lab, {})["even" if r["parity"].startswith("even") else "odd"] = r
    NUM["classes"] = {lab: {par: dict(rms100=v["rms100_um"], s68=v["s68_um"], share=v["share_of_class_pct"], stated=v["stated_um"])
                            for par, v in d.items()} for lab, d in rows.items()}
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(12, 3.9))
    x = np.arange(len(groups))
    bars = (("stated", "stated error (pitch/√12)", C["sim"]), ("odd", "odd width (mostly 1 strip)", C["stub"]),
            ("even", "even width (mostly 2 strips)", C["ours"]))
    for j, (par, lab, col) in enumerate(bars):
        v = [NUM["classes"][g]["odd"]["stated"] if par == "stated" else NUM["classes"][g][par]["rms100"] for _, _, g in groups]
        ax.bar(x + (j - 1) * 0.27, v, width=0.25, color=col, label=lab)
        for xi, vi, g in zip(x + (j - 1) * 0.27, v, [g for _, _, g in groups]):
            ax.text(xi, vi + 0.5, f"{vi:.0f}" + ("" if par == "stated" else f"\n{NUM['classes'][g][par]['share']:.0f}%"), ha="center",
                    va="bottom", fontsize=10)
    ax.set_xticks(x, [g for _, _, g in groups])
    ax.set_ylim(0, 42)
    ax.set_ylabel("hit error across the strip [µm]")
    ax.legend(frameon=False, fontsize=11, ncol=3, loc="upper center")
    style(ax)
    fig.tight_layout()
    save(fig, "classes.png")


def nn():
    """16x16 net on the 14 fit outputs: 1 sigma / (fit + LUT) per pT group; error bars = paired bootstrap of the 3-seed ensemble"""
    E = np.load(R / "reco-nn/test_errors.npz")
    rng = np.random.default_rng(1)
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(12, 3.9))
    x = np.arange(len(PTG) + 1)
    NUM["nn"] = {}
    for j, (p, col) in enumerate((("d0", C["ours"]), ("phi", C["stub"]), ("pt", C["old"]), ("z0", C["sim"]))):
        pt = E[f"truth_test_{SET[p]}|pt"]
        masks = [np.ones(len(pt), bool)] + [(pt >= lo) & (pt < hi) for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:])]
        r = np.array([NET[p][g] / OURS[p][g] for g in ("all",) + PTG])
        sd = []
        for m in masks:
            a, b = E[f"16x16|fit|{p}"][m], E[f"fit_lut|{p}"][m]
            idx = rng.integers(0, len(a), (300, len(a)))
            sd.append(np.std([s68(a[i]) / s68(b[i]) for i in idx]))
        NUM["nn"][p] = dict(ratio=dict(zip(("all",) + PTG, r.tolist())), sd=dict(zip(("all",) + PTG, sd)))
        ax.errorbar(x + (j - 1.5) * 0.12, r, yerr=sd, fmt="o", color=col, capsize=3, ms=7, label=LABEL[p].split(" [")[0])
    ax.axhline(1, color="0.3", lw=1)
    ax.axvline(0.5, color="0.75", lw=1)
    ax.set_xticks(x, ("all",) + tuple(f"{s} GeV" for s in PT_LABELS))
    ax.set_ylabel("net / lookup table\n(1σ resolution)")
    ax.set_ylim(0.84, 1.06)
    ax.legend(frameon=False, ncol=4, fontsize=12, loc="lower right")
    style(ax)
    fig.tight_layout()
    save(fig, "nn.png")


def extras():
    """quoted numbers from the reports (each re-computed by its verifier)"""
    P = load("reco-why/part1.json")
    pick = lambda d: {k: d[k] for k in ("n", "multi", "merged_first", "wrong_first", "wrong_first_given_multi")}
    NUM["rates"] = {s: {side: pick(P[s][side]["all"]) for side in ("lower", "upper")} for s in ("mu", "tt")}
    M = P["missing_mu"]
    NUM["missing"] = dict(simhits=M["all"]["ot_simhits"], missing=M["all"]["missing"], rate=M["all"]["rate"],
                          tracks=M["tracks_with_ot_simhit"], tracks_missing=M["tracks_with_missing_ot_simhit"])
    NUM["hitmodel"] = load("reco-hitmodel/bend_exact.json")
    NUM["tt"] = load("reco-hitmodel/tt_eval.json")
    NUM["nn_dsp"] = {"8x8 fit": 40, "16x16 fit": 105, "32x32 fit": 313, "16x16 all": 809, "256x128 all": 18722}  # reco-nn README (formula, not synthesis)
    NUM["nets_all"] = {f"{size}|{s}": {p: NN["nets"][size][s][p]["mean3"]["all"] for p in T5}
                       for size in NN["nets"] for s in NN["nets"][size] if all(p in NN["nets"][size][s] for p in T5)}


def main():
    formulas()
    sigma_demo()
    gap()
    ladder()
    zinfo()
    widths()
    l1()
    limit()
    steps()
    classes()
    nn()
    extras()
    (PLOTS / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(json.dumps({k: NUM[k] for k in ("gap", "steps", "l1", "sigma_demo")}, indent=1, default=float))


if __name__ == "__main__":
    main()
