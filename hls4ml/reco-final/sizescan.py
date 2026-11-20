"""Figure for 'reco final - fall26.pptx': where making the correction nets bigger stops helping. Per parameter, the 1 sigma resolution
(all 12,126 muon test tracks; z0 prompt, the rest displaced) against the net's DSPs (fpga-config/train.py dsp(): 22 tracks per 108
clocks; inputs' own cost included for the weighted-fit nets), for
  nets on FastFit inputs (no weighted fit)  reco/reco-study/scan.json (39 inputs, float, 16x16..256x256)
  nets on the weighted fit                  reco/reco-wnets/size_scan.json: per size the input set with the best holdout 1σ, its
                                            10-seed mean (fixed point) on test, ± the seed spread; ring = the knee (no larger size
                                            gains more than the seed spread on the holdout)
  nets on the best fit                      reco/reco-nn/results.json, inputs = the fit's 14 outputs, 3-seed mean
and as lines: the weighted fit alone (plots/numbers.json w_reco), the best fit + its lookup table (reco-nn baselines) and the
Cramér-Rao limit with the best fit's hits (reco/reco-hitmodel/crlb_summary.json cls+fpga ms). Writes plots/size_scan.png.

Run from outerML (numpy + matplotlib):  python hls4ml/reco-final/sizescan.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RECO = HERE.parent / "reco"
sys.path.insert(0, str(HERE.parent / "fpga-config"))
import train as T  # noqa: E402  dsp(); torch is optional there

T5 = ("d0", "z0", "phi", "pt", "eta")
LABEL = dict(d0="d0 [µm]", z0="z0 [mm]", phi="φ [mrad]", pt="pT [% of true pT]", eta="η [10⁻⁴]")
UM = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)  # the reco-nn, scan, limit and numbers.json z0 are in µm
SS = json.loads((RECO / "reco-wnets" / "size_scan.json").read_text())
RN = json.loads((RECO / "reco-nn" / "results.json").read_text())
SCAN = json.loads((RECO / "reco-study" / "scan.json").read_text())
CR = json.loads((RECO / "reco-hitmodel" / "crlb_summary.json").read_text())["cls+fpga"]["ms"]
NUM = json.loads((HERE / "plots" / "numbers.json").read_text())["table"]
hid = lambda s: tuple(int(x) for x in s.split("x"))


def main():
    plt.rcParams.update({"font.size": 12})
    fig, axs = plt.subplots(1, 5, figsize=(15, 4.1), layout="constrained")
    for ax, t in zip(axs, T5):
        sc = UM[t]
        sz = sorted((k for k in SCAN[t] if k.startswith("net ")), key=lambda k: hid(k[4:])[0])
        ax.plot([T.dsp(39, hid(k[4:])) for k in sz], [sc * SCAN[t][k]["all"] for k in sz], "o-", color="0.6", lw=2, ms=4,
                label="nets on FastFit inputs")
        best = sorted(SS["knee"][t]["best_by_size"], key=lambda b: b["dsp"])  # the best set changes with size, so sort by cost
        x = [b["dsp"] for b in best]
        y = [b["test"] for b in best]
        e = [SS["results"][f"{t}|{b['size']}|{b['set']}"]["test_std"] for b in best]
        ax.errorbar(x, y, yerr=e, fmt="o-", color="#009E73", lw=2.2, ms=5, capsize=3, label="nets on the weighted fit")
        k = next(i for i, b in enumerate(best) if b["size"] == SS["knee"][t]["size"])
        ax.plot(x[k], y[k], "o", ms=13, mfc="none", mec="#009E73", mew=2, label="where size stops helping")
        bf = [(T.dsp(14, hid(s)), sc * RN["nets"][s]["fit"][t]["mean3"]["all"]) for s in ("8x8", "16x16", "32x32", "256x128")]
        ax.plot(*zip(*bf), "o-", color="#D55E00", lw=2.2, ms=5, label="nets on the best fit")
        for v, c, ls, lab in ((NUM["w_reco"][t]["all"] * (1e-3 if t == "z0" else 1), "#009E73", ":", "weighted fit alone"),
                              (sc * RN["baselines"][t]["fit + LUT (class errors, FPGA view)"]["all"], "#D55E00", ":", "best fit alone"),
                              (sc * CR[t]["all"], "black", "--", "limit (Cramér-Rao)")):
            ax.axhline(v, color=c, ls=ls, lw=1.6, label=lab)
        ax.set(xscale="log", title=LABEL[t], xlabel="DSPs of the net")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, which="major", ls=":", color="0.75")
        ax.set_axisbelow(True)
    axs[0].set_ylabel("1σ resolution, all test tracks")
    h, l = axs[0].get_legend_handles_labels()
    order = [l.index(n) for n in ("nets on FastFit inputs", "weighted fit alone", "nets on the weighted fit", "where size stops helping",
                                  "best fit alone", "nets on the best fit", "limit (Cramér-Rao)")]
    fig.legend([h[i] for i in order], [l[i] for i in order], frameon=False, ncol=7, fontsize=10.5, loc="outside upper center")
    fig.savefig(HERE / "plots" / "size_scan.png", dpi=240)
    for t in T5:
        print(t, "knee", SS["knee"][t]["size"], [(b["size"], b["set"], round(b["test"], 4), b["dsp"]) for b in SS["knee"][t]["best_by_size"]])


if __name__ == "__main__":
    main()
