"""Narrated explainer video of L1 stubs and what our fit does with them (about 75 s, 1280x720): a pT module and the bend, the stub,
the Lorentz shift, the bend as a measurement, scattering kinks between layers, and the result on the same official stubs
(reco/kf-holistic/holistic_all.json beam rows; W/T/L from kf-holistic and kf-pileup results.json). Schematic, not to scale; the only
detector numbers quoted are the 2S Lorentz shift (about 39 um, kf-holistic report) and the measured resolutions.
Narration and rendering as limit_video.py (its narrate()). Writes video/stubs_explainer.mp4.

Run from outerML (numpy + matplotlib, macOS say, ffmpeg):  python hls4ml/reco-final/stubs_video.py
"""
import json
import math
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from limit_video import FPS, narrate, style  # noqa: E402

HERE = Path(__file__).resolve().parent
RECO = HERE.parent / "reco"
OUT = HERE / "video" / "stubs_explainer.mp4"
PS, S2, ORANGE, GREEN, INK = "#0072B2", "#CC79A7", "#D55E00", "#009E73", "#222222"
ROWS = json.loads((RECO / "kf-holistic" / "holistic_all.json").read_text())["beam"]["rows"]
GH = json.loads((RECO / "kf-holistic" / "results.json").read_text())["grid_summary"]["all|beam|final+LUT|official KF"]
GP = json.loads((RECO / "kf-pileup" / "results.json").read_text())["pu_mu"]["all"]["beam"]["grid_summary"]["final + LUT vs official KF"]
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
KF = [ROWS["official KF"][f"pt|all|{b}"] for b in BINS]
OURS = [ROWS["P2 pre-kink 0.08 at 8cm + LUT"][f"pt|all|{b}"] for b in BINS]
GAP, TH = 6.0, 1.0

SCENES = [
    ("title", "The L1 track trigger does not see every hit. It sees stubs. Here is what a stub is, and what our fit does with it.", ""),
    ("module", "Each module has two sensors, a few millimetres apart. A straight, high momentum track crosses both at the same place. A "
               "lower momentum track curves, so its upper hit is offset. That offset is the bend.", "A pT module: the bend grows as pT falls"),
    ("stub", "The module keeps only pairs with a small bend, and sends out a stub: the lower hit, plus the bend in a few bits. The "
             "default Kalman filter fits the stub positions, and uses the bend only to find the track.",
     "A stub = the lower hit + the bend (3 or 4 bits)"),
    ("lorentz", "In the magnetic field, the charge drifts sideways as it crosses the sensor, so the hit sits about forty microns off the "
                "true crossing. We subtract that shift, with one number per module.", "Lorentz shift: the hit sits off the crossing"),
    ("bend", "We also use the bend as a measurement. Together with the lower hit, it gives the track's direction at every module, which "
             "sharpens p T and phi.", "The bend as a measurement: a direction at every module"),
    ("scatter", "And we let the track kink a little at every layer, as multiple scattering does, then remove the remaining bias with a "
                "small table.", "Scattering kinks between layers, then a bias table"),
    ("result", f"On the same stubs, our fit is never worse than the Kalman filter, in any bin. Above 135 G e V, the p T resolution is "
               f"{OURS[-1]:.1f} percent, against {KF[-1]:.1f}. And the same holds at two hundred pileup.",
     "pT resolution on the same official stubs (all |η|)"),
]


def module(ax, bend, pT=None, upper_hit=True, lower_col=PS):
    for y in (0, GAP):
        ax.add_patch(Rectangle((-6, y), 12, TH, facecolor=PS, alpha=0.15, edgecolor=PS, lw=1.2))
        for k in range(-6, 7):
            ax.plot([k, k], [y + TH, y + TH + 0.25], color=PS, lw=0.8)
    ax.add_patch(Rectangle((-0.5, 0), 1, TH, facecolor=lower_col, alpha=0.8))
    if upper_hit:
        ax.add_patch(Rectangle((bend - 0.5, GAP), 1, TH, facecolor=PS, alpha=0.8))
    ax.plot([0, 0], [-1.5, GAP + TH + 1.0], "--", color="0.55", lw=1.2)
    s = bend / (GAP + 0.5)
    ax.plot([-1.0 * s, bend + 1.0 * s], [-1.0, GAP + TH + 0.5], color=INK, lw=2.6)
    if abs(bend) > 0.3:
        ax.add_patch(FancyArrowPatch((0, GAP + TH + 0.7), (bend, GAP + TH + 0.7), arrowstyle="<->", mutation_scale=14, color=ORANGE, lw=2))
        ax.text(bend / 2, GAP + TH + 1.25, "bend", color=ORANGE, ha="center", fontsize=15)
    if pT is not None:
        ax.text(-10.5, GAP + TH + 1.2, f"pT = {pT:.0f} GeV", fontsize=18, color=INK)
    ax.text(-6.3, TH / 2, "lower sensor", ha="right", va="center", fontsize=13)
    ax.text(-6.3, GAP + TH / 2, "upper sensor", ha="right", va="center", fontsize=13)
    ax.set(xlim=(-11, 11), ylim=(-2, GAP + TH + 2.2))
    ax.axis("off")


def draw(fig, key, u, cap):
    fig.clf()
    if key == "title":
        fig.text(0.5, 0.58, "Stubs", ha="center", fontsize=48, color=INK)
        fig.text(0.5, 0.45, "what the L1 track trigger sees, and what our fit does with it", ha="center", fontsize=22, color="0.35")
        return
    fig.text(0.5, 0.9, cap, ha="center", fontsize=20, color=INK)
    if key == "module":
        pT = 100 * (0.02 / 1) ** u if u < 1 else 2  # 100 -> 2 GeV
        module(fig.add_axes([0.05, 0.08, 0.9, 0.74]), bend=min(4.5, 9 / pT), pT=pT)
    elif key == "stub":
        ax = fig.add_axes([0.05, 0.08, 0.6, 0.74])
        module(ax, bend=3.0)
        ax.text(0, -1.7, "lower hit", ha="center", color=PS, fontsize=14)
        bx = fig.add_axes([0.68, 0.35, 0.29, 0.25])
        bx.axis("off")
        if u > 0.25:
            bx.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, lw=1.5, transform=bx.transAxes))
            bx.text(0.5, 0.68, "stub", ha="center", fontsize=18, color=INK, transform=bx.transAxes)
            bx.text(0.5, 0.3, "position  +  bend", ha="center", fontsize=16, color=ORANGE, transform=bx.transAxes)
        if u > 0.6:
            fig.text(0.825, 0.22, "default Kalman filter:\nfits positions, bend only\nfor finding the track", ha="center",
                     fontsize=13, color="0.35")
    elif key == "lorentz":
        ax = fig.add_axes([0.08, 0.1, 0.84, 0.72])
        ax.add_patch(Rectangle((-4, 0), 8, TH * 2, facecolor=S2, alpha=0.18, edgecolor=S2, lw=1.2))
        ax.plot([0, 0], [-1.0, 2 * TH + 1.2], color=INK, lw=2.6)
        ax.text(0.15, 2 * TH + 1.0, "true crossing", fontsize=15)
        d = 1.6 * min(1, u * 1.6)
        for y in (0.3, 0.8, 1.3, 1.8):
            ax.add_patch(FancyArrowPatch((0, y), (d * (2 * TH - y) / (2 * TH) + d * 0.0, 2 * TH), arrowstyle="->", mutation_scale=12,
                                         color=S2, lw=1.4))
        ax.add_patch(Rectangle((d - 0.5, 2 * TH + 0.02), 1.0, 0.22, facecolor=S2, alpha=0.9))
        if u > 0.5:
            ax.add_patch(FancyArrowPatch((0, -0.5), (d, -0.5), arrowstyle="<->", mutation_scale=14, color=ORANGE, lw=2))
            ax.text(d + 0.2, -0.5, "≈ 40 µm in 2S modules: we subtract it", color=ORANGE, va="center", fontsize=16)
        ax.text(-3.9, TH, "charge drifts sideways\nin the 3.8 T field", fontsize=14, color="0.35", va="center")
        ax.set(xlim=(-4.5, 8), ylim=(-1.2, 2 * TH + 1.6))
        ax.axis("off")
    elif key == "bend":
        ax = fig.add_axes([0.05, 0.08, 0.9, 0.74])
        module(ax, bend=3.0)
        if u > 0.3:
            s = 3.0 / (GAP + 0.5)
            ax.plot([-1.5 * s, 3 + 2.5 * s], [-1.5, GAP + TH + 1.5], color=ORANGE, lw=5, alpha=0.35)
            ax.text(5.5, GAP / 2, "direction\nfrom hit + bend", color=ORANGE, fontsize=16, va="center")
    elif key == "scatter":
        ax = fig.add_axes([0.07, 0.12, 0.88, 0.7])
        R = np.array([23, 36, 51, 68, 88, 108])
        rng = np.random.default_rng(3)
        k = rng.normal(0, 1, 6) * min(1, u * 1.5)
        y, slope, xs, ys = 0.0, 0.02, [0.0], [0.0]
        for r0, r1, kk in zip(np.r_[0, R[:-1]], R, k):
            y += slope * (r1 - r0)
            xs.append(r1)
            ys.append(y)
            slope += 0.006 * kk
        for r in R:
            ax.axvline(r, color=PS, lw=1, alpha=0.4)
        ax.plot(xs, ys, "o-", color=INK, lw=2.4, ms=6)
        ax.plot([0, 110], [0, 0.02 * 110], "--", color="0.6", lw=1.4, label="no scattering")
        ax.set(xlim=(-3, 115), xlabel="radius [cm]", yticks=[])
        ax.legend(frameon=False, fontsize=13, loc="upper left")
        style(ax)
        if u > 0.6:
            ax.text(60, min(ys) - 0.2, "+ a bias table at the end", fontsize=15, color=ORANGE)
    elif key == "result":
        ax = fig.add_axes([0.08, 0.14, 0.62, 0.68])
        x = np.arange(len(BINS))
        n = max(1, int(round(u * 1.5 * len(BINS))))
        ax.plot(x, KF, "o-", color="0.45", lw=2.4, ms=6, label="default L1 Kalman filter")
        ax.plot(x[:n], OURS[:n], "o-", color=ORANGE, lw=2.8, ms=7, label="our fit, same stubs")
        ax.set(xticks=x, ylim=(0, 1.1 * max(KF)), xlabel="true pT [GeV]", ylabel="pT resolution, 1σ [% of pT]")
        ax.set_xticklabels(["2–5", "5–10", "10–30", "30–65", "65–100", "100–135", "≥135"])
        ax.legend(frameon=False, fontsize=14, loc="upper left")
        style(ax)
        if u > 0.45:
            fig.text(0.74, 0.62, f"{GH['W'] + GH['T'] + GH['L']} bins\n(pT × |η| × parameter)", fontsize=15, color=INK)
            fig.text(0.74, 0.44, f"better: {GH['W']}\nequal: {GH['T']}\nworse: {GH['L']}", fontsize=17, color=ORANGE)
        if u > 0.75:
            fig.text(0.74, 0.25, f"200 pileup:\nbetter {GP['W']}, equal {GP['T']},\nworse {GP['L']}", fontsize=14, color="0.3")


def main():
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        durs, voice = narrate(tmp, SCENES)
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
        silent = tmp / "silent.mp4"
        w = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
        with w.saving(fig, str(silent), dpi=100):
            for (key, _, cap), D in zip(SCENES, durs):
                n = int(round(D * FPS))
                for f in range(n):
                    draw(fig, key, min(1.0, f / max(1, n - FPS)), cap)
                    w.grab_frame()
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(voice), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                        "-shortest", str(OUT)], check=True)
    print("wrote", OUT, f"{sum(durs):.1f} s")


if __name__ == "__main__":
    main()
