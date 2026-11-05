"""phi-frame results. Per net and input set, the learning rate with the best mean holdout NLL (as fpga-config/other.py); 3-seed
mean +- sd of the 1 sigma resolution (P84.13 - P15.87) / 2 of estimate - truth, holdout-calibrated fixed point (fixq), on the
deck's test samples (d0, phi, pT, eta: displaced; z0: prompt), all |eta| and barrel (|eta| < 0.9).
Units: d0, z0 um; phi mrad; pT GeV (pT_pred - pT_true); eta 1e-4. Writes tables/frame.json and tables/frame.tex.

Run from outerML after train.py --quantize (lnx4555: FC_CODE=$PWD/hls4ml/phi-frame/fc):
  python hls4ml/phi-frame/analysis.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAG = os.environ.get("PF_TAG", "")  # "_reco": reco hits (data_reco/, runs10_reco/)
os.environ |= dict(FC_DATA=str(HERE / f"data{TAG}"), FC_RUNS=str(HERE / "runs"))
sys.path.insert(0, os.environ.get("FC_CODE", str(HERE.parent / "fpga-config")))
from train import LRS, SEEDS, target  # noqa: E402

s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
TEST = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
DATA = {tag: dict(np.load(HERE / f"data{TAG}" / f"test_{tag}.npz")) for tag in ("prompt", "disp")}
ARMS = {"rotated": "", "global": "_global", "no phi": "_nophi"}
PICKS = [("d0", "16x16", "ff_cl"), ("z0", "8x8", "ff_cl"), ("phi", "8x8", "ff_cl"), ("eta", "8x8", "ff_cl"), ("pt", "8x8", "ff_local")]
OTHERS = [("d0", "8x8", "ff_cl"), ("d0", "8x8", "ff_local"), ("z0", "8x8", "ff_local"), ("phi", "8x8", "ff_local"),
          ("eta", "8x8", "ff_local"), ("pt", "8x8", "ff_cl")]
TEX = dict(d0=r"$d_0$ [\textmu m]", z0=r"$z_0$ [\textmu m]", phi=r"$\phi$ [mrad]", pt=r"$p_T$ [GeV]", eta=r"$\eta$ [$10^{-4}$]")


def err(t, d, p):
    """estimate - truth for FastFit + correction p (d0: p is d0 itself); as fpga-config/other.py err(), pT in GeV"""
    y = target(d, t)
    if t == "pt":
        return d["pt"] * ((1 + y / 100) / (1 + p / 100) - 1)
    return (p - y) * (1e-3 if t == "phi" else 1.0)


def fastfit(t, d):
    return err(t, d, 1e4 * d["X"][:, 3] if t == "d0" else np.zeros(len(d["X"])))


def score(e, d):
    b = d["eta"] < 0.9
    return s68(e), s68(e[b])


def arm(t, size, s):
    """3 seeds at the learning rate with the best mean holdout NLL: 1 sigma resolution (all, barrel) per seed, fixq and float"""
    f = lambda lr, sd, ext: HERE / "runs" / size / f"{t}_{s}_lr{lr:g}_seed{sd}.{ext}"
    hold = {lr: np.mean([json.loads(f(lr, sd, "json").read_text())["best_hold_nll"] for sd in SEEDS]) for lr in LRS}
    lr = min(hold, key=hold.get)
    d, out = DATA[TEST[t]], dict(lr=lr, fixq=[], float=[])
    for sd in SEEDS:
        r, m = np.load(f(lr, sd, "npz")), json.loads(f(lr, sd, "json").read_text())
        for kind in ("fixq", "float"):
            out[kind].append(score(err(t, d, r[f"{TEST[t]}_{kind}_pred_um"]), d))
        out.setdefault("phi_input_std", m["x_std"][2] if not s.endswith("_nophi") else None)
    return out


def main():
    res = {}
    for t, size, base in PICKS + OTHERS:
        d = DATA[TEST[t]]
        row = dict(fastfit=score(fastfit(t, d), d))
        for name, suffix in ARMS.items():
            row[name] = arm(t, size, base + suffix)
        res[f"{t}|{size}|{base}"] = row
        mean = lambda name: np.mean(row[name]["fixq"], 0)
        print(f"{t:4s} {size:6s} {base:9s} FastFit {row['fastfit'][0]:.4g} | " + " | ".join(
            f"{n} {mean(n)[0]:.4g} +- {np.std(row[n]['fixq'], 0)[0]:.2g} (barrel {mean(n)[1]:.4g}; float {np.mean(row[n]['float'], 0)[0]:.4g})"
            for n in ARMS), flush=True)
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "frame.json").write_text(json.dumps(res, indent=1))

    dec = dict(d0=(1, 1), z0=(1, 1), phi=(4, 4), eta=(2, 3), pt=(3, 3))  # decimals: all |eta|, barrel
    lines = []
    for t, size, base in PICKS:
        row = res[f"{t}|{size}|{base}"]
        a, b = dec[t]
        cells = [f"{row['fastfit'][0]:.{a}f} ({row['fastfit'][1]:.{b}f})"]
        for n in ARMS:
            m, sd = np.mean(row[n]["fixq"], 0), np.std(row[n]["fixq"], 0)
            cells.append(f"{m[0]:.{a}f}$\\pm${sd[0]:.{a}f}{'$^\\dagger$' if sd[0] > 0.05 * m[0] else ''} ({m[1]:.{b}f})")  # dagger: a failed seed
        net = f"${size.replace('x', r'\times')}$, " + ("inner-hit fits" if base == "ff_cl" else "per-hit offsets")
        lines.append(f"{TEX[t]} & {net} & " + " & ".join(cells) + r" \\")
    (HERE / "tables" / "frame.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
