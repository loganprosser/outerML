"""Predicted vs true scatter for all five track parameters, in the style of d0-recovery/codex/9-11 and d0-recovery/codex/plots
(plain scatter, y = x line, Pearson r in the title). Prompt held-out tracks (12,126), fixed point with round-to-nearest
(analyze.ROUND: floor truncation biases d0 by -2..-6 um), seed 42. The d0 row is the barrel, like the codex sample.
Methods: FastFit | old 8x8 prompt-trained net (all five params) | the recommended recipe
(pT, eta: FastFit; phi: 16x16 + hit features flat-trained; d0: 32x32 + hit features flat-trained; z0: FastFit - 196 um).
Writes plots/pred_vs_true_all.png and plots/pred_vs_true_d0_by_pt.png (barrel, by true pT, like
d0-recovery/codex/plots/outer_only_dxy_pred_vs_actual_by_pt_bin.png).

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/deck/pred_vs_true.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTER = HERE.parents[1]
sys.path.insert(0, str(OUTER / "small-NN" / "eta-vs-param")), sys.path.insert(0, str(OUTER / "hls4ml" / "summary"))
from plot_small_nn_vs_eta import predictions, s68  # noqa: E402
from displaced_eval import RUNS, W, samples  # noqa: E402
import analyze  # noqa: E402
from analyze import FIXED, forward  # noqa: E402
from train import load  # noqa: E402

PLOTS = HERE / "plots"
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
COL = {"FastFit": "tab:blue", "old": "tab:red", "new": "tab:green"}


def new_nets(P):
    """Flat-prior d0 (32x32) and phi (16x16) nets with hit features, on the prompt test tracks: residuals in plot units."""
    D = samples("ff_hitfeat")
    assert np.allclose(D["prompt"]["true"], -P["zero_d0"], atol=1e-3)  # same tracks, same order
    sd = torch.load(RUNS / "results" / f"nll_direct_32x32_ff_hitfeat_d0_disp{W}_seed42.pt")
    mu, _ = forward(sd, D["prompt"]["x"], FIXED)
    d0 = (mu[:, 0] * D["bundle"].y_std[0] + D["bundle"].y_mean[0]) * 1e4 - D["prompt"]["true"]
    a, _, va, _ = load("direct", "ff_hitfeat", cols=[2])
    _, _, _, bd = load("direct", "ff_hitfeat", cols=[2], displace=W)  # the flat-trained net's own standardization
    sd = torch.load(RUNS / "results" / f"nll_direct_16x16_ff_hitfeat_phi_disp{W}_seed42.pt")
    mu, _ = forward(sd, ((a["x_full"][va] - bd.x_mean) / bd.x_std).astype(np.float64), FIXED)
    phi = 1e3 * wrap(a["fast_fit"][va][:, 2] + mu[:, 0] * bd.y_std[0] + bd.y_mean[0] - a["y_truth"][va][:, 2])
    return dict(d0=d0, phi=phi)


def main():
    analyze.ROUND = True
    P = predictions(42)
    N = new_nets(P)
    t = P["truth_raw"]
    true = dict(pt=P["pt"], eta=t[:, 1], phi=t[:, 2], d0=1e4 * t[:, 3], z0=t[:, 4])
    # residuals -> predictions in the same units as true (pt %, phi mrad, cot theta, d0/z0 um)
    pred = lambda R: dict(pt=true["pt"] * (1 + R["pt"] / 100), eta=np.arcsinh(np.sinh(true["eta"]) + R["cot"]),
                          phi=true["phi"] + R["phi"] / 1e3, d0=true["d0"] + R["d0"], z0=true["z0"] + R["z0"] / 1e4)
    ff, old, sh = pred(P["fastfit"]), pred(P["nn"]), pred(P["shifted"])
    new = dict(ff, phi=true["phi"] + N["phi"] / 1e3, d0=true["d0"] + N["d0"], z0=sh["z0"])
    rows = [("pt", r"$p_T$ [GeV]", "", "FastFit (η bias table untested)"),
            ("eta", r"$\eta$", "", "FastFit (as is)"),
            ("phi", r"$\phi$ [rad]", "", "16×16 + hit features, flat-trained"),
            ("d0", r"$d_0$ [$\mu$m]", "", "32×32 + hit features, flat-trained"),
            ("z0", r"$z_0$ [cm]", "", f"FastFit − {P['z0_offset_um']:.0f} µm")]
    lim = dict(pt=(0, 205), eta=(-2.9, 2.9), phi=(-np.pi, np.pi), d0=(-40, 40), z0=(-16, 16))
    barrel = P["eta"] < 0.9
    fig, ax = plt.subplots(5, 3, figsize=(12, 19.5))
    for i, (k, lab, _, recipe) in enumerate(rows):
        for j, (m, name, p) in enumerate((("FastFit", "FastFit", ff), ("old", "old: 8×8, prompt-trained", old),
                                          ("new", recipe, new))):
            s = barrel if k == "d0" else slice(None)
            panel(ax[i, j], true[k][s], p[k][s], lab + (r", $|\eta|<0.9$" if k == "d0" else ""), name, COL[m], lim[k], k)
    fig.suptitle("Predicted vs true: FastFit | old 8×8 net | recommended  (prompt test tracks, fixed point)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(PLOTS / "pred_vs_true_all.png", dpi=150)
    plt.close(fig)

    # d0 in the barrel by true pT: where the information is (codex's by-pT figure)
    edges = (2, 30, 65, 100, 135, np.inf)
    fig, ax = plt.subplots(3, 5, figsize=(17, 10.8), sharex=True, sharey=True)
    for i, (m, name, p) in enumerate((("FastFit", "FastFit", ff["d0"]), ("old", "old 8×8\nprompt-trained", old["d0"]),
                                      ("new", "new 32×32 + hit feat.\nflat-trained", new["d0"]))):
        for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            s = barrel & (P["pt"] >= lo) & (P["pt"] < hi)
            panel(ax[i, j], true["d0"][s], p[s], r"$d_0$ [$\mu$m]", f"{lo}–{hi:g} GeV" if np.isfinite(hi) else f"≥{lo} GeV",
                  COL[m], (-40, 40), "d0", ylabel=f"{name}\npredicted $d_0$ [$\\mu$m]" if j == 0 else None)
    [x.set_xlabel("") for x in ax[:-1].flat]
    fig.suptitle(r"$d_0$ predicted vs true, barrel ($|\eta|<0.9$) prompt test tracks, by true $p_T$", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PLOTS / "pred_vs_true_d0_by_pt.png", dpi=150)
    plt.close(fig)


def panel(a, t, p, lab, name, color, lim, k, ylabel=""):
    r = np.corrcoef(t, p)[0, 1]
    e = 1e3 * wrap(p - t) if k == "phi" else p - t
    e = 1e4 * e if k == "z0" else e
    unit = dict(pt="GeV", eta="", phi="mrad", d0="µm", z0="µm")[k]
    slope = np.cov(p, t)[0, 1] / np.var(t, ddof=1)
    a.scatter(t, np.clip(p, *lim), s=3, alpha=0.2, linewidths=0, color=color, rasterized=True)
    a.plot(lim, lim, "k--", lw=0.9)
    a.set_xlim(lim), a.set_ylim(lim), a.set_aspect("equal")
    a.set_title(f"{name}\nr = {r:.3f}  slope {slope:.2f}  bias {np.median(e):+.2g}  core {s68(e):.3g} {unit}  n={len(t):,}", fontsize=8)
    a.set_xlabel(f"true {lab}")
    a.set_ylabel(f"predicted {lab}" if ylabel == "" else (ylabel or ""))
    a.grid(alpha=0.2)


if __name__ == "__main__":
    main()
