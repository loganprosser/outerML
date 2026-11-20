"""Plots and numbers for 'reco final - fall26.pptx' (build_deck.py): the sim-hit recipe on reco hits, from the start.
Five methods, all on the same 12,126 muon-gun test tracks (d0, phi, pT, eta: displaced copies, true d0 flat in +-2 mm; z0: prompt):
  ff_sim     FastFit (unweighted least squares: circle in x-y, line z(s)) on sim hits
  ff_reco    FastFit on reco hits
  sim_sim    the chosen FPGA nets of 'we need the hits' (fpga-config/runs) on sim hits
  sim_reco   the same trained nets, unchanged, fed reco hits (fixed point with their own holdout-calibrated bits)
  reco_reco  the same recipe retrained on reco hits (phi-frame/runs10_reco, picked by extract_reco_nets.py)
  w_reco     the hit-error-weighted helix fit W on the same reco hits (reco-study/fits.py, no scattering; data/w_fit.npz = columns
             63-67 of fpga-config/data_recofit on lnx4555: W - FastFit in train.py's target units)
  wn_reco    W + the small correction nets of reco/reco-wnets (report_features.md: per parameter the cheapest input set and size within 1%
             of the best on the holdout; no scattering-fit inputs); data/w_nets_opt.npz, the 10-seed mean of fixed-point corrections to W
Nets: the learning rate with the best mean holdout NLL, then the mean prediction of 3 seeds (as reco-limits and reco-deck).
Hit errors: reco/reco-hits/reco_hits.npz (sim and reco hit per track and slot, CMSSW's stated covariance).
1 sigma resolution = (P84.13 - P15.87) / 2 of (estimate - truth). Units: d0 um, z0 um (shown in mm), phi mrad, pT % of the true pT
(per-bin plots: GeV), eta 1e-4. Writes plots/*.png and plots/numbers.json.

Run from outerML (numpy + matplotlib; reco-final/data/ from extract_reco_nets.py on lnx4555):
  python hls4ml/reco-final/make_plots.py
"""
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
FC = HERE.parent / "fpga-config"
PLOTS = HERE / "plots"
SEEDS, LRS = (42, 1337, 2024), ("0.003", "0.001", "0.0003")
T5 = ("d0", "z0", "phi", "pt", "eta")
SET = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
CH = dict(d0=("16x16", "ff_cl"), z0=("8x8", "ff_cl"), phi=("8x8", "ff_cl"), eta=("8x8", "ff_cl"), pt=("8x8", "ff_local"))
METHODS = ("ff_sim", "sim_sim", "ff_reco", "sim_reco", "reco_reco", "w_reco", "wn_reco")
NAME = dict(ff_sim="FastFit, sim hits", sim_sim="sim-trained nets, sim hits", ff_reco="FastFit, reco hits",
            sim_reco="sim-trained nets, reco hits", reco_reco="nets retrained on reco hits", w_reco="error-weighted fit, reco hits",
            wn_reco="error-weighted fit + nets, reco hits")
C = dict(ff_sim="0.68", sim_sim="#0072B2", ff_reco="0.42", sim_reco="#E69F00", reco_reco="#CC79A7", w_reco="#009E73", wn_reco="#D55E00")
LABEL = dict(d0="d0 [µm]", z0="z0 [mm]", phi="φ [mrad]", pt="pT [% of true pT]", eta="η [10⁻⁴]")
SCALE = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)  # z0 shown in mm
# pT groups, colours, markers and binning of hits-deck/make_plots.py
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
GROUPS = ("all", "barrel", "endcap", "pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf")
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
MARKERS = ("o", "s", "^", "D", "P")
ETA_EDGES = np.round(np.arange(0, 2.81, 0.2), 2)
MIN_TRACKS, BOOT = 20, 1000
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
NUM = {}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fct = module("fc_train", FC / "train.py")  # target(), SETS, forward_fx (torch is optional there)


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle=":", color="0.68")
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=240)
    plt.close(fig)


# ------------------------------------------------------------------ data and predictions
S = {tag: dict(np.load(FC / "data" / f"test_{tag}.npz")) for tag in ("prompt", "disp")}
R = {tag: dict(np.load(HERE / "data" / f"test_{tag}.npz")) for tag in ("prompt", "disp")}
for tag in S:  # same tracks and truth; phi_t differs: it is measured from each sample's own innermost hit
    for k in ("d0", "z0", "pt", "eta", "c_t", "eta_t"):
        assert np.allclose(S[tag][k], R[tag][k]), (tag, k)
DATA = dict(ff_sim=S, sim_sim=S, ff_reco=R, sim_reco=R, reco_reco=R, w_reco=R, wn_reco=R)
RN = np.load(HERE / "data" / "reco_nets.npz")
RMETA = json.loads(str(RN["meta"]))


def sim_nets(t):
    """the chosen sim-hit net's 3 seeds: (meta, predictions on sim, on reco) with predictions = {tag: (pred [3,N], sigma [3,N])}"""
    size, st = CH[t]
    stem = lambda lr, sd: FC / "runs" / size / f"{t}_{st}_lr{lr}_seed{sd}"
    js = lambda lr, sd: json.loads(Path(f"{stem(lr, sd)}.json").read_text())
    lr = min(LRS, key=lambda lr: np.mean([js(lr, sd)["best_hold_nll"] for sd in SEEDS]))
    on = {"sim": {}, "reco": {}}
    for tag in ("prompt", "disp"):
        for which, D in (("sim", S), ("reco", R)):
            p, s = [], []
            for sd in SEEDS:
                m = js(lr, sd)
                W = [(np.array(w), np.array(b)) for w, b in m["weights"]]
                x = (D[tag]["X"][:, fct.SETS[m["inputs"]]] - np.array(m["x_mean"])) / np.array(m["x_std"])
                mu, lv = fct.forward_fx(W, x, m["int_bits_cal"])  # as quantize.py: the deployed fixed-point net
                p.append(mu[:, 0] * m["y_std"] + m["y_mean"])
                s.append(np.exp(np.clip(0.5 * lv[:, 0], -30, 30)) * m["y_std"])
                if which == "sim":  # this path reproduces the stored fixed-point predictions
                    assert np.allclose(p[-1], np.load(f"{stem(lr, sd)}.npz")[f"{tag}_fixq_pred_um"], atol=1e-6), (t, sd, tag)
            on[which][tag] = (np.array(p), np.array(s))
    m = js(lr, SEEDS[0])
    return dict(size=size, inputs=st, lr=lr, n_in=m["n_in"], dsp=m["dsp"], seeds=list(SEEDS)), on["sim"], on["reco"]


NETS, PRED = {}, {m: {} for m in METHODS}
for t in T5:
    meta, on_sim, on_reco = sim_nets(t)
    NETS[t] = dict(sim=meta, reco=RMETA[t])
    for tag in ("prompt", "disp"):
        ff = lambda D: 1e4 * D[tag]["X"][:, 3] if t == "d0" else np.zeros(len(D[tag]["d0"]))  # FastFit: d0 itself, zero correction
        PRED["ff_sim"].setdefault(t, {})[tag] = dict(mean=ff(S))
        PRED["ff_reco"].setdefault(t, {})[tag] = dict(mean=ff(R))
        for m, (p, s) in (("sim_sim", on_sim[tag]), ("sim_reco", on_reco[tag])):
            PRED[m].setdefault(t, {})[tag] = dict(seeds=p, sigma=s, mean=p.mean(0))
        p, s = RN[f"{t}_{tag}_pred"].astype(np.float64), RN[f"{t}_{tag}_sigma"].astype(np.float64)
        PRED["reco_reco"].setdefault(t, {})[tag] = dict(seeds=p, sigma=s, mean=p.mean(0))
WF = np.load(HERE / "data" / "w_fit.npz")
for tag in ("prompt", "disp"):  # same tracks and hits: FastFit's five columns and the truth match the reco test sets
    assert np.allclose(WF[f"{tag}_ff"], R[tag]["X"][:, :5]) and np.allclose(WF[f"{tag}_d0"], R[tag]["d0"]), tag
    w = WF[f"{tag}_w"].astype(np.float64)  # W - FastFit: d0, z0 um; phi urad; pT % of the FastFit curvature; eta 1e-4
    for i, t in enumerate(("d0", "z0", "phi", "pt", "eta")):
        PRED["w_reco"].setdefault(t, {})[tag] = dict(mean=1e4 * R[tag]["X"][:, 3] + w[:, 0] if t == "d0" else w[:, i])
WN = np.load(HERE / "data" / "w_nets_opt.npz")
for tag in ("prompt", "disp"):  # the nets predict corrections to W (d0: d0 itself); re-expressed relative to FastFit as the others
    w = WF[f"{tag}_w"].astype(np.float64)
    for i, t in enumerate(("d0", "z0", "phi", "pt", "eta")):
        p = WN[f"{t}_{tag}_pred_all"].astype(np.float64).mean(0)
        mean = p if t == "d0" else 100 * ((1 + w[:, 3] / 100) * (1 + p / 100) - 1) if t == "pt" else w[:, i] + p
        PRED["wn_reco"].setdefault(t, {})[tag] = dict(mean=mean)


def err(t, d, p):
    """estimate - truth: d0 um (p = d0), z0 um (p = correction to FastFit z0), phi mrad, pT % of the true pT, eta 1e-4"""
    if t == "d0":
        return p - 1e4 * d["d0"]
    y = fct.target(d, t)
    return 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)


def masks(d):
    out = dict(all=np.ones(len(d["d0"]), bool), barrel=d["eta"] < 0.9, endcap=d["eta"] >= 0.9)
    for g, lo, hi in zip(GROUPS[3:], PT_EDGES[:-1], PT_EDGES[1:]):
        out[g] = (d["pt"] >= lo) & (d["pt"] < hi)
    return out


E = {m: {t: err(t, DATA[m][SET[t]], PRED[m][t][SET[t]]["mean"]) for t in T5} for m in METHODS}
NUM["table"] = {m: {t: {g: s68(E[m][t][q]) for g, q in masks(DATA[m][SET[t]]).items()} for t in T5} for m in METHODS}
NUM["pt_gev"] = {m: {g: s68((E[m]["pt"] / 100 * DATA[m]["disp"]["pt"])[q]) for g, q in masks(DATA[m]["disp"]).items()} for m in METHODS}
NUM["nets"] = NETS
NUM["n_tracks"] = int(len(S["disp"]["d0"]))


def within(m, t):
    """fraction of tracks with |prediction - target| < 1 and 2 of the net's own predicted sigma, per seed then the mean; all tracks,
    then per true-pT group (hits-deck within()). An exact Gaussian sigma gives 0.683 and 0.954."""
    d, P = DATA[m][SET[t]], PRED[m][t][SET[t]]
    y = 1e4 * d["d0"] if t == "d0" else fct.target(d, t)
    out = []
    for lo, hi in [(0, np.inf)] + list(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        q = (d["pt"] >= lo) & (d["pt"] < hi)
        f = [[float(np.mean(np.abs(p[q] - y[q]) < k * s[q])) for k in (1, 2)] for p, s in zip(P["seeds"], P["sigma"])]
        out.append(dict(lo=lo, hi=hi, n=int(q.sum()), within1=float(np.mean(f, 0)[0]), within2=float(np.mean(f, 0)[1])))
    return out


NUM["within_sigma"] = {m: {t: within(m, t) for t in T5} for m in ("sim_sim", "sim_reco", "reco_reco")}


# ------------------------------------------------------------------ 1 sigma resolution and the formula
def sigma_demo():
    """FastFit's d0 errors on reco hits: the 16-84% band that defines the 1 sigma resolution"""
    shutil.copy(HERE.parent / "reco-deck" / "plots" / "f_sigma.png", PLOTS / "f_sigma.png")  # typeset there (latex_png)
    e = E["ff_reco"]["d0"]
    q16, q84 = np.percentile(e, [15.87, 84.13])
    NUM["sigma_demo"] = dict(q16=float(q16), q84=float(q84), sigma=s68(e), rms=float(np.sqrt(np.mean((e - e.mean()) ** 2))),
                             inside=float(np.mean((e > q16) & (e < q84))))
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
    for ax, lim, log in ((axs[0], 2000, False), (axs[1], 20000, True)):
        ax.set_xticks(np.linspace(-lim, lim, 5))
        ax.hist(e, bins=np.linspace(-lim, lim, 121), color=C["ff_reco"], alpha=0.85)
        ax.axvspan(q16, q84, color="#0072B2", alpha=0.2, lw=0)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("d0 error: FastFit − true d0 [µm]")
        ax.set_ylabel("tracks")
        if log:
            ax.set_yscale("log")
        style(ax)
    top = axs[0].get_ylim()[1]
    axs[0].set_ylim(0, top * 1.22)
    axs[0].annotate("", xy=(q84, top * 1.05), xytext=(q16, top * 1.05), arrowprops=dict(arrowstyle="<->", color="0.2", lw=1.4))
    axs[0].text(0, top * 1.08, f"central 68% of tracks: 2 × {NUM['sigma_demo']['sigma']:.0f} µm", ha="center", va="bottom", fontsize=12)
    fig.tight_layout()
    save(fig, "sigma_demo.png")


# ------------------------------------------------------------------ what a reco hit is
H = np.load(HERE.parent / "reco" / "reco-hits" / "reco_hits.npz")


def hit_residuals():
    """per hit: reco - sim across the strip (r-phi), along z and along r [um], CMSSW's stated sigma along the same axes, barrel flag
    (|z| < 120 cm), 2S flag (stated error along the strip > 5 mm: 5 cm strips; PS macro-pixels are 1.5 mm)"""
    Sh, Rh, Cv = H["sim"], H["reco"], H["cov"]
    ok = (Sh[..., 0] > -998) & (Rh[..., 0] > -998)
    r = np.hypot(Sh[..., 0], Sh[..., 1])
    ph, rh = np.stack([-Sh[..., 1] / r, Sh[..., 0] / r], -1), np.stack([Sh[..., 0] / r, Sh[..., 1] / r], -1)
    D = Rh - Sh
    proj = lambda u: np.sqrt(np.abs(Cv[..., 0] * u[..., 0] ** 2 + 2 * Cv[..., 1] * u[..., 0] * u[..., 1] + Cv[..., 2] * u[..., 1] ** 2))
    out = dict(rphi=1e4 * (D[..., :2] * ph).sum(-1), z=1e4 * D[..., 2], r=1e4 * (np.hypot(Rh[..., 0], Rh[..., 1]) - r),
               st_rphi=1e4 * proj(ph), st_z=1e4 * np.sqrt(np.abs(Cv[..., 3])), st_r=1e4 * proj(rh), barrel=np.abs(Sh[..., 2]) < 120)
    out["along_st"] = np.where(out["barrel"], out["st_z"], out["st_r"])
    out["is2s"] = out["along_st"] > 5000
    return ok, out


def reco_hit():
    """left: what the strips see (schematic, numbers illustrative); centre, right: measured reco - sim for barrel 2S hits"""
    from matplotlib.patches import Rectangle
    ok, h = hit_residuals()
    m = ok & h["barrel"] & h["is2s"]
    NUM["barrel_2s"] = dict(n=int(m.sum()), rphi=s68(h["rphi"][m]), z=s68(h["z"][m]), st_rphi=float(np.median(h["st_rphi"][m])),
                            st_z=float(np.median(h["st_z"][m])), z_inside=float(np.mean(np.abs(h["z"][m]) < 25300)))
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained", gridspec_kw=dict(width_ratios=(1.55, 1, 1)))
    a = ax[0]
    P, T, TAN = 90.0, 290.0, 0.266  # 2S pitch [um], drawing thickness, tan of the Lorentz angle (sim: 0.07 / T x 3.8 T)
    a.add_patch(Rectangle((-315, 0), 630, T, color="#EAF2FA", ec="0.5", lw=1))
    x0, x1 = -69.0, 59.0  # where the muon enters and leaves the sensor
    ys = np.linspace(8, T - 8, 9)
    xs = x0 + (x1 - x0) * ys / T
    land = xs + TAN * (T - ys)
    fired = sorted({int(np.round(v / P)) for v in land})
    for k in range(-3, 4):
        on = k in fired
        a.add_patch(Rectangle((k * P - 22, T), 44, 14, color="#E69F00" if on else "0.55"))
        a.text(k * P, T + 26, "1" if on else "0", ha="center", va="bottom", fontsize=13, fontweight="bold", color="#E69F00" if on else "0.45")
    a.plot([x0 - 0.25 * (x1 - x0), x1 + 0.2 * (x1 - x0)], [-0.25 * T, 1.2 * T], color="k", lw=2, zorder=4)
    for x, y, lx in zip(xs, ys, land):
        a.annotate("", (lx, T - 2), (x, y), arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.9, alpha=0.8))
        a.plot(x, y, "o", color="#0072B2", ms=3.5, zorder=5)
    xc = np.mean([k * P for k in fired])
    xreco = xc - TAN * T / 2
    xsim = x0 + (x1 - x0) / 2
    a.plot(xsim, T / 2, "*", color="#D55E00", ms=17, mec="k", mew=0.8, zorder=6)
    a.plot(xreco, -40, "^", color="#CC79A7", ms=13, mec="k", mew=0.8, zorder=6, clip_on=False)
    a.vlines(xreco, -40, T, color="#CC79A7", ls=":", lw=1.5)
    a.annotate("sim hit: the muon's\ncrossing (Geant4)", (xsim, T / 2), (-300, 205), fontsize=10.5, color="#D55E00",
               arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1))
    a.text(xreco + 50, -48, "reco hit: centre of the fired\nstrips − mean drift", fontsize=10.5, color="#9E4F86", va="center")
    a.text(-300, 70, "charge drifts to the strips,\ntilted by the 3.8 T field", fontsize=10.5, color="#0072B2")
    a.text(-320, T + 75, "binary: each strip 1 or 0", fontsize=10.5, ha="left", color="0.3")
    a.set(xlim=(-330, 330), ylim=(-75, T + 110), xlabel=f"across the strips [µm], pitch {P:.0f} µm (2S)", yticks=[])
    a.set_title("what a strip sensor reports (schematic)", fontsize=13)
    a.spines[["top", "right", "left"]].set_visible(False)
    b = NUM["barrel_2s"]
    for a, key, lim, half, unit, sc, title in ((ax[1], "rphi", 120, P / 2, "µm", 1, "across the strip (r-φ)"),
                                               (ax[2], "z", 40, 25.1, "mm", 1e-3, "along the strip (z)")):
        a.hist(sc * h[key][m], bins=np.linspace(-lim, lim, 81), color="#0072B2", alpha=0.85)
        for v in (-half, half):
            a.axvline(v, color="#D55E00", ls="--", lw=1.3)
        a.set(xlim=(-lim, lim), xlabel=f"reco − sim [{unit}]", ylabel="hits")
        a.set_title(f"barrel 2S, {title}", fontsize=13)
        style(a)
    ax[1].text(0.98, 0.97, f"±pitch/2\n1σ {b['rphi']:.0f} µm\nstated {b['st_rphi']:.0f} µm", transform=ax[1].transAxes, ha="right",
               va="top", fontsize=10.5, color="0.25")
    ax[2].text(0.5, 0.06, f"±strip length/2: a flat box\n1σ {b['z'] / 1e3:.1f} mm, stated {b['st_z'] / 1e3:.1f} mm", transform=ax[2].transAxes,
               ha="center", va="bottom", fontsize=10.5, color="0.25", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    save(fig, "reco_hit.png")


def hit_errors():
    """measured 1 sigma of reco - sim per radius slot, across the strip and along it (barrel: z, endcap: r), with the stated sigma"""
    ok, h = hit_residuals()
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained", sharey=True)
    NUM["hit_errors"] = {}
    for a, reg, along, lab in ((axs[0], "barrel", "z", "along the strip (z)"), (axs[1], "endcap", "r", "along the strip (r)")):
        sel = h["barrel"] if reg == "barrel" else ~h["barrel"]
        rows = []
        for k in range(6):
            m = ok[:, k] & sel[:, k]
            rows.append(dict(slot=k + 1, n=int(m.sum()), share_2s=float(np.mean(h["is2s"][:, k][m])), rphi=s68(h["rphi"][:, k][m]),
                             along=s68(h[along][:, k][m]), st_rphi=float(np.median(h["st_rphi"][:, k][m])),
                             st_along=float(np.median(h[f"st_{along}"][:, k][m])), r=float(np.median(np.hypot(*H["sim"][:, k, :2][m].T)))))
        NUM["hit_errors"][reg] = rows
        x = np.arange(6)
        for dx, key, col, name in ((-0.2, "rphi", "#0072B2", "r-φ"), (0.2, "along", "#D55E00", lab)):
            v = [r[key] for r in rows]
            a.bar(x + dx, v, 0.38, color=col, label=name)
            a.plot(x + dx, [r[f"st_{key}"] for r in rows], "_", color="k", ms=22, mew=2, label="stated σ (CMSSW)" if key == "rphi" else None)
            for xi, vi in zip(x + dx, v):
                a.text(xi, vi * 1.25, f"{vi / 1e3:.1f} mm" if vi >= 1000 else f"{vi:.0f}", ha="center", va="bottom", fontsize=9.5)
        a.set_yscale("log")
        a.set_ylim(8, 2e5)
        a.set_xticks(x, [f"{r['slot']}\n{'2S' if r['share_2s'] > 0.5 else 'PS'}\n{r['r']:.0f} cm" for r in rows])
        a.set_xlabel("hit slot, module type, median radius")
        a.set_title(f"{reg} ({'|z| < 120 cm' if reg == 'barrel' else '|z| ≥ 120 cm'})", fontsize=14)
        style(a)
    axs[0].set_ylabel("hit error: 1σ of reco − sim [µm]")
    for a in axs:
        a.legend(frameon=False, fontsize=11, loc="upper left")
    save(fig, "hit_errors.png")


def latex_png(name, tex, size=20):
    """typeset one formula (pdflatex standalone) -> transparent PNG (reco-deck/make_plots.py)"""
    import fitz  # pymupdf
    doc = (r"\documentclass[border=2pt]{standalone}\usepackage{amsmath,amssymb}\begin{document}"
           rf"\fontsize{{{size}}}{{{int(size * 1.2)}}}\selectfont ${tex}$\end{{document}}")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "f.tex").write_text(doc)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "f.tex"], cwd=d, check=True, capture_output=True)
        fitz.open(Path(d) / "f.pdf")[0].get_pixmap(dpi=600, alpha=True).save(PLOTS / name)


def fit_formula():
    """FastFit's two unweighted least-squares sums, typeset"""
    latex_png("f_ff.png", r"\text{FastFit:}\quad \min_{a,b,c}\sum_i \bigl(x_i^2+y_i^2+a\,x_i+b\,y_i+c\bigr)^2,\qquad "
                          r"\min_{z_0,\,\lambda}\sum_i \bigl(z_i-z_0-s_i\tan\lambda\bigr)^2")


# ------------------------------------------------------------------ bars: 1 sigma resolution per parameter
def bars5(keys, name, ratio, rlab, upright=False, percent=False):
    """one panel per track parameter: all tracks and barrel, one bar per method; ratio=(new, ref) written above as rlab ×r"""
    plt.rcParams.update({"font.size": 12})
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.9), layout="constrained")
    w = 0.8 / len(keys)
    for ax, t in zip(axs, T5):
        top = 0
        for j, k in enumerate(keys):
            for i, g in enumerate(("all", "barrel")):
                v = SCALE[t] * NUM["table"][k][t][g]
                x = i + (j - (len(keys) - 1) / 2) * w
                ax.bar(x, v, w * 0.92, color=C[k], label=NAME[k] if i == 0 else None)
                ax.text(x, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8.5, rotation=90 if len(keys) > 3 or upright else 0)
                top = max(top, v)
        a, b = ratio
        ax.set_ylim(0, top * 1.42)
        r = NUM['table'][a][t]['all'] / NUM['table'][b][t]['all']
        ax.text(0.5, 0.97, f"{rlab} {100 * (r - 1):+.0f}%" if percent else f"{rlab} ×{r:.1f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=11.5, color=C[a] if C[a] not in ("0.42", "0.68") else "0.3", fontweight="bold")
        ax.set_xticks([0, 1], ["all", "barrel"])
        ax.set_title(LABEL[t], fontsize=12.5)
        style(ax)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=len(keys), fontsize=11, loc="outside upper center")
    save(fig, name)


# ------------------------------------------------------------------ per (pT, |eta|) bin
def binned(d, values):
    """1 sigma resolution per (pT group, |eta| bin), 16-84% bootstrap interval"""
    rng = np.random.default_rng(42)
    out = []
    for g, (plo, phi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        in_pt = (d["pt"] >= plo) & (d["pt"] < phi)
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            m = in_pt & (d["eta"] >= elo) & (d["eta"] < ehi)
            n = int(m.sum())
            if n < MIN_TRACKS:
                continue
            v = values[m]
            q = np.percentile(v[rng.integers(0, n, (BOOT, n))], [15.87, 84.13], axis=1)
            boot = (q[1] - q[0]) / 2
            out.append(dict(group=g, eta=(elo + ehi) / 2, n=n, value=s68(v), ci=np.quantile(boot, (0.16, 0.84))))
    return out


def plot_by_pt(rows, ylim, ylabel, title, name):
    """hits-deck plot_by_pt (same figure size, axes and legend)"""
    fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
    for g, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        sub = [r for r in rows if r["group"] == g]
        x, y = np.array([r["eta"] for r in sub]), np.array([r["value"] for r in sub])
        ci = np.array([r["ci"] for r in sub])
        lab = rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T={lo:g}$–{hi:g} GeV"
        ax.errorbar(x, y, yerr=np.vstack((y - ci[:, 0], ci[:, 1] - y)), fmt=MARKERS[g] + "-", color=COLORS[g],
                    linewidth=1.8, markersize=5, capsize=2.3, label=f"{lab} · N={sum(r['n'] for r in sub)}")
    ax.set_yscale("log")
    ax.set_xlim(0, 3)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(0, 3.01, 0.4))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvline(2.8, color="0.55", linestyle="--", linewidth=0.8)
    ax.axvspan(2.8, 3.0, color="0.95", zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=9.5)
    save(fig, name)


SYM = dict(d0=(r"d_0", r"$\mu$m"), z0=(r"z_0", "mm"), phi=(r"\phi", "mrad"), pt=(r"p_T", "GeV"), eta=(r"\eta", r"$10^{-4}$"))
NETNAME = dict(d0="16×16 NN", z0="8×8 NN", phi="8×8 NN", eta="8×8 NN", pt="8×8 NN")  # inputs: on the slide
TITLE = dict(ff_sim="FastFit, sim hits", ff_reco="FastFit, reco hits", sim_sim="{net} trained and tested on sim hits",
             sim_reco="{net} trained on sim hits, fed reco hits", reco_reco="{net} retrained on reco hits")


def per_bin():
    """resolution vs true |eta| per pT group, one plot per method and parameter, the same y range per parameter; pT in GeV"""
    plt.rcParams.update({"font.size": 11.5})
    NUM["bins"] = {}
    for t in T5:
        rows = {}
        for m in ("sim_sim", "sim_reco", "ff_reco", "reco_reco"):
            d = DATA[m][SET[t]]
            v = E[m][t] * (d["pt"] / 100 if t == "pt" else SCALE[t])
            rows[m] = binned(d, v)
        allv = [r["value"] for rs in rows.values() for r in rs]
        ylim = (10 ** np.floor(np.log10(min(allv) / 1.5)), 10 ** np.ceil(np.log10(max(allv) * 1.5)))
        sym, unit = SYM[t]
        for m, rs in rows.items():
            sample = "prompt" if t == "z0" else "displaced"
            plot_by_pt(rs, ylim, rf"1σ resolution of ${sym}$ [{unit}]", TITLE[m].format(net=NETNAME[t]) + f" · {sample}",
                       f"pb_{t}_{m}.png")
        pair = lambda a, b: [(x, y) for x in rows[a] for y in rows[b] if (x["group"], x["eta"]) == (y["group"], y["eta"])]
        NUM["bins"][t] = dict(
            simnet=dict(total=len(pair("sim_sim", "sim_reco")), worse=sum(y["value"] > x["value"] for x, y in pair("sim_sim", "sim_reco")),
                        median_ratio=float(np.median([y["value"] / x["value"] for x, y in pair("sim_sim", "sim_reco")])),
                        min_ratio=float(min(y["value"] / x["value"] for x, y in pair("sim_sim", "sim_reco"))),
                        max_ratio=float(max(y["value"] / x["value"] for x, y in pair("sim_sim", "sim_reco"))),
                        vs_ff_reco_worse=sum(y["value"] > x["value"] for x, y in pair("ff_reco", "sim_reco")),
                        vs_ff_reco_total=len(pair("ff_reco", "sim_reco"))),
            retrained=dict(total=len(pair("ff_reco", "reco_reco")), better=sum(y["value"] < x["value"] for x, y in pair("ff_reco", "reco_reco")),
                           median_ratio_ff=float(np.median([y["value"] / x["value"] for x, y in pair("ff_reco", "reco_reco")])),
                           median_ratio_sim=float(np.median([y["value"] / x["value"] for x, y in pair("sim_sim", "reco_reco")]))))


# ------------------------------------------------------------------ the video's figure: methods overlaid, vs |eta| and vs pT
OVNAME = dict(ff_sim="FastFit, sim hits", sim_sim="NN trained on sim, sim hits", ff_reco="FastFit, reco hits",
              sim_reco="NN trained on sim, reco hits", reco_reco="NN trained on reco, reco hits", w_reco="error-weighted fit, reco hits",
              wn_reco="error-weighted fit + nets, reco hits")


def overlay():
    """per parameter, 1 sigma resolution vs true |eta| (all pT, 0.2 bins) and vs true pT group (all |eta|); colour = method, dashed =
    sim hits, solid = reco hits. ov1_{t}: FastFit and the sim-trained net; ov2_{t}: plus the net retrained on reco; ov3_{t}: FastFit,
    the retrained net and the error-weighted fit, reco hits only. Same y range"""
    plt.rcParams.update({"font.size": 12})
    NUM["overlay"] = {}
    for t in T5:
        res = {}
        for m in METHODS:
            d, v = DATA[m][SET[t]], SCALE[t] * E[m][t]
            eta = [((lo + hi) / 2, s68(v[q])) for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:])
                   if (q := (d["eta"] >= lo) & (d["eta"] < hi)).sum() >= MIN_TRACKS]
            res[m] = dict(eta=eta, pt=[s68(v[(d["pt"] >= lo) & (d["pt"] < hi)]) for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:])])
        NUM["overlay"][t] = res
        span = lambda ms: (min(v := [y for m in ms for y in [e[1] for e in res[m]["eta"]] + res[m]["pt"]]) / 1.6, max(v) * 1.6)
        for name, keys in ((f"ov1_{t}.png", ("ff_sim", "sim_sim", "ff_reco", "sim_reco")), (f"ov2_{t}.png", METHODS[:5]),
                           (f"ov3_{t}.png", ("ff_reco", "reco_reco", "w_reco")), (f"ov4_{t}.png", ("reco_reco", "w_reco", "wn_reco"))):
            ylim = span(keys if name[:3] in ("ov3", "ov4") else METHODS[:5])  # ov1 and ov2 share one range, ov3 (reco only) its own
            fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
            for m in keys:
                kw = dict(color=C[m], ls="--" if m.endswith("_sim") else "-", lw=2.2, marker="o", ms=4, label=OVNAME[m])
                axs[0].plot(*zip(*res[m]["eta"]), **kw)
                axs[1].plot(range(5), res[m]["pt"], **kw)
            axs[0].set(xlabel="true |η|", xlim=(0, 2.5))
            axs[1].set(xlabel="true pT [GeV]", xlim=(-0.3, 4.3))
            axs[1].set_xticks(range(5), ["0-30", "30-65", "65-100", "100-135", "≥135"])
            for ax in axs:
                ax.set(yscale="log", ylim=ylim, ylabel=f"1σ resolution, {LABEL[t]}")
                style(ax, "both")
            fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=len(keys) if len(keys) < 5 else 3, fontsize=11, loc="outside upper center")
            save(fig, name)


# ------------------------------------------------------------------ predicted vs true per pT group (real, prompt tracks)
def corr_by_pt(true, pred, pt, lim, label, xlabel, ylabel, name, ticks=None, beyond="the axes", share=True):
    """hits-deck corr_by_pt: 2D histograms (log colour), equal axes, one colour per pT group"""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
    fig, ax = plt.subplots(1, 5, figsize=(13, 3.3), layout="constrained", sharey=share)
    out = []
    for g, (a, lo, hi) in enumerate(zip(ax, PT_EDGES[:-1], PT_EDGES[1:])):
        k = (pt >= lo) & (pt < hi)
        r = lim(k)
        st = dict(lo=lo, hi=hi, n=int(k.sum()), true_sd=float(np.std(true[k])), core=s68(pred[k] - true[k]),
                  outside=float(np.mean((pred[k] < r[0]) | (pred[k] > r[1]))))
        out.append(st)
        c = np.array(to_rgb(COLORS[g]))
        cmap = LinearSegmentedColormap.from_list(f"pt{g}", [0.8 + 0.2 * c, c, 0.55 * c])
        a.hist2d(true[k], pred[k], bins=40, range=[r, r], norm=LogNorm(), cmap=cmap, rasterized=True)
        a.plot(r, r, "k--", lw=0.8)
        a.set_title(rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T$ {lo:g}–{hi:g} GeV", fontsize=13, color=c)
        box = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5)
        a.text(0.04, 0.96, label(st), transform=a.transAxes, va="top", fontsize=11, color="0.2", bbox=box)
        a.text(0.96, 0.04, f"{st['n']:,} tracks" + (f"\n{100 * st['outside']:.0f}% beyond {beyond}" if st["outside"] > 0.01 else ""),
               transform=a.transAxes, ha="right", fontsize=10, color="0.35", bbox=box)
        a.set(xlabel=xlabel, aspect="equal")
        if ticks:
            a.set_xticks(ticks)
        a.grid(alpha=0.25)
    ax[0].set_ylabel(ylabel)
    save(fig, name)
    return out


def corr():
    """predicted against true on the real (prompt) test tracks, per pT group: sim-trained nets on reco hits, and retrained nets.
    phi is in the nets' frame (innermost hit at phi = 0); pT = FastFit pT corrected by the net"""
    plt.rcParams.update({"font.size": 12})
    T = R["prompt"]
    X, pt = T["X"], T["pt"]
    sig = lambda v: f"{v:.{max(1 - int(np.floor(np.log10(abs(v)))), 0)}f}"  # 2 significant digits
    sym = lambda v: lambda k: (-float(np.percentile(np.abs(v[k]), 99.5)), float(np.percentile(np.abs(v[k]), 99.5)))
    ff_pt = pt * np.abs(T["c_t"] / X[:, 0])
    NUM["corr_by_pt"] = {}
    for m in ("sim_reco", "reco_reco"):
        p = lambda t: PRED[m][t]["prompt"]["mean"]
        d0p = p("d0")
        L = 1000.0  # d0: true spread ~9 um, the errors ~0.1-0.5 mm: equal axes wide enough to show them, the same for both stages
        NUM["corr_by_pt"][m] = {}
        for t, true, pred, lim, unit, label, kw in (
                ("d0", 1e4 * T["d0"], d0p, lambda k: (-L, L), r"$d_0$ [$\mu$m]",
                 lambda st: f"1σ resolution {st['core']:.0f} µm\ntrue d0 spread {st['true_sd']:.0f} µm", dict(beyond=f"±{L:.0f} µm")),
                ("z0", T["z0"] * 10, (1e4 * X[:, 4] + p("z0")) / 1e3, lambda k: (-120, 120), r"$z_0$ [mm]",
                 lambda st: f"1σ resolution {sig(st['core'])} mm\ntrue z0 spread {st['true_sd']:.0f} mm", dict(ticks=(-100, 0, 100))),
                ("phi", 1e3 * T["phi_t"], 1e3 * X[:, 2] + 1e-3 * p("phi"), sym(1e3 * T["phi_t"]), r"$\phi$ [mrad]",
                 lambda st: f"1σ resolution {sig(st['core'])} mrad\ntrue φ spread {sig(st['true_sd'])} mrad", dict(share=False)),
                ("eta", T["eta_t"], X[:, 1] + 1e-4 * p("eta"), sym(T["eta_t"]), r"$\eta$",
                 lambda st: f"1σ resolution {sig(1e4 * st['core'])}×10⁻⁴\ntrue η spread {sig(st['true_sd'])}", dict(share=False)),
                ("pt", pt, ff_pt / (1 + p("pt") / 100), lambda k: (float(np.floor(pt[k].min())), float(np.ceil(np.percentile(pt[k], 99.5)))),
                 r"$p_T$ [GeV]", lambda st: f"1σ resolution {sig(st['core'])} GeV\ntrue pT spread {sig(st['true_sd'])} GeV", dict(share=False))):
            NUM["corr_by_pt"][m][t] = corr_by_pt(true, pred, pt, lim, label, f"true {unit}", f"predicted {unit}", f"corr_{t}_{m}.png", **kw)


# ------------------------------------------------------------------ error distributions
def err_dist():
    """full error distributions (log scale), all five parameters: sim nets on sim hits, FastFit on reco, sim nets on reco, retrained"""
    plt.rcParams.update({"font.size": 11.5})
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.9), layout="constrained")
    NUM["tails"] = {}
    for ax, t in zip(axs, T5):
        lim = 6 * SCALE[t] * NUM["table"]["ff_reco"][t]["all"]
        bins = np.linspace(-lim, lim, 81)
        NUM["tails"][t] = {}
        for m, kind in (("sim_sim", "stepfilled"), ("ff_reco", "step"), ("sim_reco", "step"), ("reco_reco", "step")):
            v = SCALE[t] * E[m][t]
            ax.hist(np.clip(v, -lim, lim), bins, histtype=kind, color=C[m], lw=1.8, alpha=0.5 if kind == "stepfilled" else 1,
                    label=NAME[m])
            NUM["tails"][t][m] = float(np.mean(np.abs(v) > lim))
        ax.set(yscale="log", xlim=(-lim, lim), xlabel=f"error {LABEL[t]}")
        ax.set_title(LABEL[t], fontsize=12.5)
        style(ax)
    axs[0].set_ylabel("tracks (last bins: overflow)")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=4, fontsize=11, loc="outside upper center")
    save(fig, "err_dist.png")


def main():
    PLOTS.mkdir(exist_ok=True)
    sigma_demo()
    reco_hit()
    hit_errors()
    fit_formula()
    bars5(("ff_sim", "ff_reco"), "bars_ff.png", ("ff_reco", "ff_sim"), "reco ÷ sim:")
    bars5(("sim_sim", "ff_reco", "sim_reco"), "bars_simnet.png", ("sim_reco", "sim_sim"), "reco ÷ sim:")
    bars5(("sim_sim", "ff_reco", "sim_reco", "reco_reco"), "bars_retrained.png", ("reco_reco", "sim_sim"), "retrained ÷ sim:")
    bars5(("ff_reco", "reco_reco", "w_reco"), "bars_weighted.png", ("w_reco", "reco_reco"), "weighted ÷ NN:", upright=True)
    bars5(("reco_reco", "w_reco", "wn_reco"), "bars_wnet.png", ("wn_reco", "w_reco"), "nets on the fit:", upright=True, percent=True)
    per_bin()
    overlay()
    corr()
    err_dist()
    (PLOTS / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    for m in METHODS:
        print(f"{m:10}", "  ".join(f"{t} {SCALE[t] * NUM['table'][m][t]['all']:.4g} ({SCALE[t] * NUM['table'][m][t]['barrel']:.4g})" for t in T5))


if __name__ == "__main__":
    main()
