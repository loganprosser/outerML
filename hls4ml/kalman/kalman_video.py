"""Narrated explainer video of the Kalman work (about 100 s, 1280x720): FastFit (all stubs at once, unweighted) against the Kalman
filter (one stub at a time: predict, update) on a toy barrel track in the side view, where the filter sits in the chain, what the
improved filter adds, the Frankenstein (improved filter + net), and the results on the same official stubs from kf-nn/res_g17.json
and res_pu.json (1 sigma per pT bin, W/T/L cells) with the DSP counts of kf-nn/report.md section 6.
The toy uses the hit errors of reco-final/limit_video.py (PS 1.467 mm/sqrt12, 2S 50.25 mm/sqrt12) and a Gaussian kink at every layer;
the filter on it is a real 2-state Kalman filter (z, dz/dr). Narration and rendering as limit_video.py (its narrate()).
Writes video/kalman_explainer.mp4.

Run from outerML (numpy + matplotlib, macOS say, ffmpeg):  python hls4ml/kalman/kalman_video.py
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reco-final"))
from limit_video import COL, FPS, KINK_R, PS, R, S2, SIG, TH0, narrate, style  # noqa: E402

OUT = HERE / "video" / "kalman_explainer.mp4"
ORANGE, GREEN, INK, GREY, PINK = "#D55E00", "#009E73", "#222222", "0.45", "#CC3399"
G17 = json.loads((HERE / "kf-nn" / "res_g17.json").read_text())
PU = json.loads((HERE / "kf-nn" / "res_pu.json").read_text())
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
BLAB = ["2–5", "5–10", "10–30", "30–65", "65–100", "100–135", "≥135"]
MODELS = [("a NN 16x16", "FastFit + net (old method)", ORANGE, "o-"), ("official KF", "default L1 Kalman filter", GREY, "s--"),
          ("improved KF + LUT", "improved Kalman filter + bias table", GREEN, "o-"), ("c NN 16x16", "Frankenstein", PINK, "D-")]
row = lambda m, p, b, res=G17: res["beam"]["rows"][m][f"{p}|all|{b}"]
wtl = lambda key, res=G17: res["beam"]["wtl"][key]
W_OLD, W_IMP, W_FR = wtl("a NN 16x16 vs official KF"), wtl("improved KF + LUT vs official KF"), wtl("c NN 16x16 vs improved KF + LUT")
P_OLD, P_IMP, P_FR = (wtl(k, PU) for k in ("a NN 16x16 vs official KF", "improved KF + LUT vs official KF", "c NN 16x16 vs improved KF + LUT"))
P_FRK = wtl("c NN 16x16 vs official KF", PU)
F_FRK = wtl("c NN 16x16 vs official KF")
# DSP = ceil(multiplies x 22/108), kf-nn/report.md section 6: (low, high); FastFit itself is not counted, c's extra inputs (91) are an estimate
COST = [("default L1 Kalman filter", 79, 111, GREY), ("improved Kalman filter", 185, 308, GREEN),
        ("FastFit + net (old method)", 846, 846, ORANGE), ("Frankenstein", 185 + 1435 + 91, 308 + 1435 + 91, PINK)]
fmt3 = lambda c: f"{c['W']} / {c['T']} / {c['L']}"

# ---------------------------------------------------------------- toy track (side view, z relative to the true straight track)
rng = np.random.default_rng(7)
TH = rng.normal(0, TH0, len(KINK_R))
PATH = (np.clip(R[:, None] - KINK_R[None, :], 0, None) * 10 * TH).sum(1)  # true z at each layer [mm], kinks of 10 TH mm per cm
HITS = PATH + rng.normal(0, SIG)
FF = np.polyfit(R, HITS, 1)  # FastFit: one line through all stubs, every stub counted the same -> (slope, z0)


kink = lambda r: np.diag([0.0, (10 * TH0) ** 2]) if r in KINK_R else np.zeros((2, 2))  # slope noise of a kink at layer r


def kalman():
    """outside-in 2-state filter (z at r, dz/dr in mm/cm) with a kink of TH0 at every layer: states per layer and the beam-line state"""
    order = np.argsort(-R)
    x, P = np.array([HITS[order[0]], 0.0]), np.diag([SIG[order[0]] ** 2, 1.0 ** 2])  # rough seed: outermost stub, direction unknown
    out = [(R[order[0]], x.copy(), P.copy(), x.copy(), P.copy())]
    H = np.array([[1.0, 0.0]])
    for i in list(order[1:]) + [None]:
        r0, r1 = out[-1][0], (R[i] if i is not None else 0.0)
        F = np.array([[1.0, r1 - r0], [0.0, 1.0]])
        xp, Pp = F @ x, F @ (P + kink(r0)) @ F.T
        if i is None:
            out.append((0.0, xp, Pp, xp, Pp))
            break
        S = H @ Pp @ H.T + SIG[i] ** 2
        K = Pp @ H.T / S
        x, P = xp + (K * (HITS[i] - xp[0])).ravel(), (np.eye(2) - K @ H) @ Pp
        out.append((r1, xp, Pp, x.copy(), P.copy()))
    return out


KF = kalman()

SCENES = [
    ("title", "We fitted the same official L1 stubs three ways: our old FastFit plus a net, the Kalman filter, and a Kalman filter "
              "with a net after it.", ""),
    ("fastfit", "FastFit takes all the stubs at once, and fits one circle and one line through them, with every stub counted the same. "
                "In this side view, the outer strip stubs are five centimetres long, so they pull the line off. A small net then "
                "corrects the parameters.", "FastFit: all stubs at once, each counted the same"),
    ("kalman", "The Kalman filter takes the stubs one at a time. It carries the track to the next layer, and the uncertainty grows. "
               "Then it updates with that layer's stub, weighted by the stub's error. A long strip stub barely moves it. A short "
               "pixel stub pins it down.", "Kalman filter: one stub at a time, predict, then update"),
    ("chain", "So the Kalman filter does not build the stubs. It takes FastFit's place: the same stubs in, the same five parameters "
              "out, plus their error matrix.", "The filter replaces FastFit, not the stubs"),
    ("improved", "We gave the filter the ingredients of our full fit: the Lorentz shift, the bend as a measurement, scattering between "
                 "layers, and the material before the first layer, then a small bias table. It then ties our full fit in every cell, "
                 "at 185 to 308 DSPs instead of 683.", "The improved filter: the ingredients of our full fit"),
    ("results", f"On the same stubs, our old method is worse than the default filter in {W_OLD['L']} of 112 cells. The improved filter, "
                f"with its bias table, is better in {W_IMP['W']}, and worse in none.", "1σ on the same stubs (gun17 muons, no pileup)"),
    ("franken", f"Then the Frankenstein: the improved filter, followed by a small net. The net gets the filter's parameters, its error "
                f"matrix, the chi squared, which layers had stubs, and each stub's residual. It beats the filter alone in "
                f"{W_FR['W']} of 112 cells, and loses none: about 3 to 6 percent in z zero and eta above 10 G e V, almost nothing "
                f"in phi.", "Frankenstein: the improved filter, then a small net"),
    ("cost", "The catch is cost. The filter alone needs 185 to 308 DSPs. The Frankenstein's nets add about 1,400 more, for those few "
             "percent.", "DSPs (multiply count, no synthesis)"),
    ("summary", f"At two hundred pileup, with nothing retrained, the order is the same. The improved filter is better than the default "
                f"in {P_IMP['W']} cells and worse in none, and the Frankenstein beats the filter in {P_FR['W']}.",
     "Same stubs, better / equal / worse cells (of 112)"),
]


def toy_axes(ax, note):
    ax.set(xlim=(-3, 115), ylim=(-22, 22), xlabel="radius r [cm]", ylabel="z − true straight track [mm]")
    for r, c in zip(R, COL):
        ax.axvline(r, color=c, lw=1, alpha=0.35)
    ax.text(R[1], 19.5, "pixel (PS) layers", color=PS, ha="center", fontsize=12)
    ax.text(R[4], 19.5, "strip (2S) layers", color=S2, ha="center", fontsize=12)
    ax.text(114, -20.5, note, ha="right", fontsize=11, color=GREY)
    style(ax)


def stubs(ax, alpha=1.0):
    ax.plot(np.r_[0, KINK_R, R[-1]], np.r_[0, 0, PATH], color=INK, lw=2, alpha=0.8, label="true path")
    for i in range(6):
        ax.errorbar(R[i], HITS[i], yerr=SIG[i], fmt="o", color=COL[i], ms=7, capsize=5, lw=2.2, alpha=alpha)


def box(fig, x, y, w, h, text, color, size=15):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", transform=fig.transFigure, facecolor="white",
                                      edgecolor=color, lw=2.2))
    fig.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color)


def arrow(fig, x0, x1, y):
    fig.patches.append(plt.Arrow(x0, y, x1 - x0, 0, width=0.025, transform=fig.transFigure, color=GREY))


def res_axes(ax, p, ylab, models, k=7):
    x = np.arange(7)
    for m, lab, c, sty in models:
        ax.plot(x[:k], [row(m, p, b) for b in BINS][:k], sty, color=c, lw=2.4, ms=6, label=lab)
    ax.set(xticks=x, xlim=(-0.4, 6.4), ylabel=ylab, xlabel="true pT [GeV]")
    ax.set_xticklabels(BLAB, fontsize=10)
    style(ax)


def draw(fig, key, u, cap):
    fig.clf()
    fig.patches.clear()
    if key == "title":
        fig.text(0.5, 0.6, "Kalman filter vs FastFit + net", ha="center", fontsize=42, color=INK)
        fig.text(0.5, 0.47, "and the two combined, on the same official L1 stubs", ha="center", fontsize=22, color="0.35")
        return
    fig.text(0.5, 0.92, cap, ha="center", fontsize=20, color=INK)
    if key == "fastfit":
        ax = fig.add_axes([0.07, 0.14, 0.58, 0.7])
        toy_axes(ax, "toy track, side view")
        stubs(ax)
        rr = np.linspace(0, 112, 50)
        if u > 0.2:
            ax.plot(rr, np.polyval(FF, rr), color=ORANGE, lw=2.6, label="FastFit line")
            ax.plot(0, FF[1], "o", color=ORANGE, ms=9)
            ax.annotate(f"z0 off by {FF[1]:.1f} mm", (0, FF[1]), (8, FF[1] + (4 if FF[1] < 12 else -6)), color=ORANGE, fontsize=14,
                        arrowprops=dict(arrowstyle="->", color=ORANGE))
        ax.legend(frameon=False, loc="lower left", fontsize=12)
        if u > 0.6:
            fig.text(0.69, 0.7, "real stubs, z0 1σ at 2–5 GeV:", fontsize=14, color=INK)
            for j, (m, lab, c) in enumerate((("FastFit", "FastFit", ORANGE), ("a NN 16x16", "FastFit + net", ORANGE),
                                             ("official KF", "default Kalman filter", GREY))):
                fig.text(0.69, 0.62 - 0.07 * j, f"{lab}: {row(m, 'z0', '2-5'):.1f} mm", fontsize=15, color=c)
    elif key == "kalman":
        ax = fig.add_axes([0.07, 0.14, 0.86, 0.7])
        toy_axes(ax, "toy track, side view; our filter runs outside-in")
        stubs(ax, alpha=0.35)
        r_now = 112 - 112 * u
        for (ra, _, _, xa, Pa), (rb, *_) in zip(KF[:-1], KF[1:]):
            if r_now >= ra:
                break
            rr = np.linspace(ra, max(rb, r_now), 40)
            d = rr - ra
            mu = xa[0] + xa[1] * d
            Pq = Pa + kink(ra)
            sd = np.sqrt(Pq[0, 0] + 2 * d * Pq[0, 1] + d * d * Pq[1, 1])
            ax.fill_between(rr, mu - sd, mu + sd, color=ORANGE, alpha=0.25, lw=0)
            ax.plot(rr, mu, color=ORANGE, lw=1.6)
        for r, xp, Pp, xu, Pu in KF:
            if r_now <= r and r > 0:
                ax.errorbar(r + 1.2, xu[0], yerr=math.sqrt(Pu[0, 0]), fmt="o", color=GREEN, ms=7, capsize=5, lw=2.4)
        if r_now <= 1:
            xu, Pu = KF[-1][3], KF[-1][4]
            ax.errorbar(0, xu[0], yerr=math.sqrt(Pu[0, 0]), fmt="o", color=GREEN, ms=9, capsize=6, lw=2.6)
            ax.text(2, -16, f"at the beam: z0 = {xu[0]:+.1f} ± {math.sqrt(Pu[0, 0]):.1f} mm   (FastFit line: {FF[1]:+.1f} mm)",
                    fontsize=14, color=GREEN)
        ax.plot([], [], color=ORANGE, lw=6, alpha=0.4, label="predicted track ± 1σ")
        ax.errorbar([], [], yerr=[], fmt="o", color=GREEN, label="after the update")
        ax.legend(frameon=False, loc="upper left", fontsize=12, bbox_to_anchor=(0.0, 0.93))
    elif key == "chain":
        ys = (0.6, 0.32)
        fig.text(0.06, ys[0] + 0.12, "old method", fontsize=16, color=ORANGE)
        fig.text(0.06, ys[1] + 0.12, "Kalman filter", fontsize=16, color=GREEN)
        for y, (b1, c1), last in ((ys[0], ("FastFit", ORANGE), "net → 5 parameters"),
                                  (ys[1], ("Kalman filter", GREEN), "5 parameters\n+ error matrix")):
            box(fig, 0.06, y, 0.18, 0.09, "the track's stubs", INK)
            arrow(fig, 0.25, 0.32, y + 0.045)
            box(fig, 0.33, y, 0.2, 0.09, b1, c1, 17)
            if u > 0.25 or y == ys[0]:
                arrow(fig, 0.54, 0.61, y + 0.045)
                box(fig, 0.62, y, 0.3, 0.09, last, c1)
        if u > 0.5:
            fig.text(0.5, 0.15, "same stubs in, same parameters out: the filter takes FastFit's place, and a net can still follow it",
                     ha="center", fontsize=15, color="0.3")
    elif key == "improved":
        rows = [("", "default L1 Kalman filter", "improved Kalman filter"), ("Lorentz shift", "not corrected", "subtracted, per module"),
                ("Bend", "only to find the track", "used as a measurement"),
                ("Scattering", "an extra φ error per stub", "process noise between layers"),
                ("Material before layer 1", "–", "one kink at 8 cm"), ("Bias table", "–", "a lookup, no DSPs"),
                ("DSPs", "79 to 111", "185 to 308")]
        n = 1 + min(len(rows) - 1, int(u * 1.4 * (len(rows) - 1)) + 1)
        for j, r in enumerate(rows[:n]):
            y = 0.76 - 0.095 * j
            for x, t, c in zip((0.06, 0.36, 0.66), r, (INK, GREY, GREEN)):
                fig.text(x, y, t, fontsize=17 if j else 16, color=c, weight="bold" if j == 0 else "normal")
        if u > 0.8:
            fig.text(0.5, 0.06, "our full Gauss-Newton fit: 683 DSPs; the improved filter + bias table ties it in all 112 cells", ha="center", fontsize=15,
                     color="0.3")
    elif key in ("results", "franken"):
        mods = MODELS[:3] if key == "results" else MODELS
        k = 7 if key == "franken" else max(1, int(round(u * 1.5 * 7)))
        if key == "results":
            a1, a2 = fig.add_axes([0.07, 0.17, 0.4, 0.62]), fig.add_axes([0.57, 0.17, 0.4, 0.62])
            res_axes(a1, "pt", "pT 1σ [% of pT]", mods, k)
            res_axes(a2, "z0", "z0 1σ [mm]", mods, k)
            top = lambda p: 1.08 * max(row(m, p, b) for m, *_ in mods for b in BINS)  # fixed axes while the lines draw in
            a1.set_ylim(0, top("pt"))
            a2.set_ylim(0, top("z0"))
            a1.legend(frameon=False, fontsize=12, loc="upper left")
            if u > 0.55:
                fig.text(0.5, 0.025, f"vs the default filter, better / equal / worse cells:  old method {fmt3(W_OLD)}    "
                                     f"improved filter + bias table {fmt3(W_IMP)}", ha="center", fontsize=14, color=INK)
        else:
            fig.text(0.05, 0.76, "net inputs:", fontsize=15, color=INK)
            for j, t in enumerate(("the filter's 5 parameters", "their error matrix", "χ² (position, bend)", "which layers had stubs",
                                   "each stub's residual")):
                if u > 0.08 * j:
                    fig.text(0.06, 0.69 - 0.065 * j, "• " + t, fontsize=14, color=PINK)
            a2 = fig.add_axes([0.42, 0.17, 0.25, 0.6])
            a3 = fig.add_axes([0.74, 0.17, 0.25, 0.6])
            sel = [MODELS[2], MODELS[3]] if u > 0.4 else [MODELS[2]]
            res_axes(a2, "z0", "z0 1σ [mm]", sel)
            res_axes(a3, "eta", "η 1σ [10⁻⁴]", sel)
            for a in (a2, a3):
                a.set_xticklabels(BLAB, fontsize=8, rotation=40)
            fig.legend(*a2.get_legend_handles_labels(), frameon=False, fontsize=13, loc="lower left", bbox_to_anchor=(0.04, 0.2))
            if u > 0.6:
                fig.text(0.5, 0.025, f"vs the improved filter + bias table, better / equal / worse: {fmt3(W_FR)} (z0, φ, pT, η);  "
                                     f"d0 {fmt3(G17['free']['wtl']['c NN 16x16 vs improved KF + LUT'])}", ha="center", fontsize=14,
                         color=INK)
    elif key == "cost":
        ax = fig.add_axes([0.3, 0.16, 0.62, 0.64])
        n = max(1, int(round(u * 1.6 * len(COST))))
        for j, (lab, lo, hi, c) in enumerate(COST[:n]):
            y = len(COST) - 1 - j
            ax.barh(y, lo, color=c, height=0.55)
            ax.barh(y, hi - lo, left=lo, color=c, alpha=0.35, height=0.55)
            ax.text(hi + 25, y, f"{lo}" if lo == hi else f"{lo:,}–{hi:,}", va="center", fontsize=14, color=INK)
        ax.set(yticks=range(len(COST)), xlim=(0, 2100), xlabel="DSPs")
        ax.set_yticklabels([c[0] for c in COST][::-1], fontsize=14)
        style(ax)
        fig.text(0.05, 0.025, "ranges: default filter 4 or 5 parameters; improved filter from stubs already chosen (185) to the full\n"
                              "filter with a smoother (308).  FastFit itself not counted.  Frankenstein: nets 1,435, plus an estimated "
                              "91 for their extra inputs.", fontsize=11, color=GREY)
    elif key == "summary":
        cols = ("", "vs default filter,\nno pileup", "vs default filter,\n200 pileup", "vs improved filter,\n200 pileup", "DSPs")
        rows = [("FastFit + net (old method)", fmt3(W_OLD), fmt3(P_OLD), "", "846 + FastFit"),
                ("improved Kalman filter", fmt3(W_IMP), fmt3(P_IMP), "", "185–308"),
                ("Frankenstein", fmt3(F_FRK), fmt3(P_FRK), fmt3(P_FR), "1,711–1,834")]
        xs = (0.05, 0.36, 0.53, 0.7, 0.86)
        for x, t in zip(xs, cols):
            fig.text(x, 0.72, t, fontsize=15, color=INK, weight="bold")
        n = max(1, int(round(u * 1.6 * len(rows))))
        for j, r in enumerate(rows[:n]):
            for x, t, c in zip(xs, r, (MODELS[0][2], MODELS[2][2], MODELS[3][2])[j:j + 1] * 5):
                fig.text(x, 0.58 - 0.11 * j, t, fontsize=17, color=c)
        fig.text(0.05, 0.12, "cells: 7 pT bins × 4 |η| regions × 4 parameters; equal = 95% bootstrap interval contains 0, or under 20 "
                             "muons.\nImproved filter with its bias table; default filter without one.  No synthesis.", fontsize=12,
                 color=GREY)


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
    print("wrote", OUT, f"{sum(durs):.1f} s", f"toy: FastFit z0 {FF[1]:+.2f} mm, filter z0 {KF[-1][3][0]:+.2f} ± "
          f"{math.sqrt(KF[-1][4][0, 0]):.2f} mm")


if __name__ == "__main__":
    main()
