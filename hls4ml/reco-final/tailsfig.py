"""Figure for 'reco final - fall26.pptx', where the tails of the best model come from (reco/reco-tails, report.md):
  left   the scattering angles of the muons at each layer, measured from the truth sim hits (bend and dip planes, analysis.py kinks()),
         in units of the Highland width theta0 used by the limit, against a Gaussian
  right  share of tracks with an error beyond 4x their own limit sigma, per true-pT group, for the best model and for the same fit on
         the truth sim hits + Gaussian hit errors (real scattering, ideal readout); results.json counterfactual_rate_pct
Writes plots/tails.png and plots/tails.json (the numbers quoted on the slide).

Run from outerML (numpy + matplotlib):  python hls4ml/reco-final/tailsfig.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RT = HERE.parent / "reco" / "reco-tails"
RES = json.loads((RT / "results.json").read_text())
G = ["pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf"]
TICKS = ["<30", "30–65", "65–100", "100–135", "≥135"]
T5 = ("d0", "z0", "phi", "pt", "eta")
SHOW = dict(z0=("z0", "#009E73"), phi=("φ", "#0072B2"), pt=("pT", "#D55E00"))
BEST, CF = "best model (LUT + net)", "sim hits + Gaussian hit noise, R2, + LUT shift of the best model (mean of 8 draws)"
GAUSS4 = RES["meta"]["gauss_beyond_4sigma_pct"]


def kinks():
    """analysis.py kinks() on the prompt copies: bend plane (per-track curvature scale removed) and dip plane, in theta0"""
    k = np.load(RT / "tails_test_prompt.npz")["kink"]
    dphi, exp, th = k[:, 0], k[:, 1], k[:, 4]
    al = -np.nansum(dphi * exp, 1) / np.nansum(exp ** 2, 1)
    v = np.r_[(k[:, 2] / k[:, 0] * (dphi + al[:, None] * exp) / th).ravel(), (k[:, 3] / th).ravel()]
    return v[np.isfinite(v)]


def main():
    plt.rcParams.update({"font.size": 13})
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.0), layout="constrained")
    v = kinks()
    h, e = np.histogram(v, bins=np.linspace(-12, 12, 97), density=True)
    c = (e[1:] + e[:-1]) / 2
    a.semilogy(c[h > 0], h[h > 0], "o", color="#0072B2", ms=4.5, label=f"measured, {len(v):,} angles")
    xx = np.linspace(-12, 12, 400)
    a.semilogy(xx, np.exp(-xx ** 2 / 2) / math.sqrt(2 * math.pi), "--", color="black", lw=1.8, label="Gaussian (what the limit assumes)")
    a.set(ylim=(1e-5, 1), xlabel="scattering angle at a layer [θ0, the Highland width]", ylabel="share of angles (density)",
          title="Scattering in the material: not Gaussian")
    a.legend(frameon=False, loc="upper right", fontsize=11.5)
    x = np.arange(5)
    for t, (lab, col) in SHOW.items():
        act = [RES["counterfactual_rate_pct"][t][BEST][g] for g in G]
        cf = [RES["counterfactual_rate_pct"][t][CF][g] for g in G]
        b.semilogy(x, act, "o-", color=col, lw=2.2, ms=6)
        b.semilogy(x, cf, "s--", color=col, lw=1.8, ms=6, mfc="white")
        b.text(4.15, act[-1] * dict(z0=1.0, phi=0.72, pt=1.4)[t], lab, color=col, va="center", fontsize=13)
    b.axhline(GAUSS4, color="black", lw=1.2, ls=":")
    b.text(0, GAUSS4 * 1.35, f"Gaussian: {GAUSS4:.3f}%", fontsize=11.5)
    b.plot([], [], "o-", color="0.3", label="best model, real hits")
    b.plot([], [], "s--", color="0.3", mfc="white", label="same fit, real scattering + ideal hits")
    b.legend(frameon=False, loc="upper left", fontsize=12)
    b.set(xticks=x, xlim=(-0.2, 4.5), ylim=(3e-3, 10), xlabel="true pT [GeV]", ylabel="tracks beyond 4× their own limit [%]",
          title="Low pT: scattering gives the tail; high pT: hits")
    b.set_xticklabels(TICKS)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, which="major", ls=":", color="0.8")
        ax.set_axisbelow(True)
    fig.savefig(HERE / "plots" / "tails.png", dpi=240)
    hf = RES["hit_flags"]
    flag = "kept hit with |pitch residual| > 4 sigma"
    out = dict(beyond3=float(100 * np.mean(np.abs(v) > 3)), beyond5=float(100 * np.mean(np.abs(v) > 5)),
               reproduced_lowpt={t: RES["counterfactual_rate_pct"][t][CF][G[0]] / RES["counterfactual_rate_pct"][t][BEST][G[0]] for t in T5},
               own_tail_lowpt={t: RES["tail_rates_pct"][t][G[0]]["A_per_track"] for t in T5},
               own_tail_highpt={t: RES["tail_rates_pct"][t][G[4]]["A_per_track"] for t in T5},
               badhit_tail_highpt={t: hf[f"{t} pT>=135"]["flags"][flag]["tail_pct"] for t in T5},
               badhit_core_highpt={t: hf[f"{t} pT>=135"]["flags"][flag]["core_pct"] for t in T5},
               z0_tail_mm=RES["size_pT<30"]["z0"]["median_abs_err_tail_mm"], z0_core_mm=RES["size_pT<30"]["z0"]["median_abs_err_core_mm"],
               chi2_2=RES["chi2_flags_pT<30"]["any parameter"]["final_chi2_after_drop"]["2"])
    (HERE / "plots" / "tails.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
