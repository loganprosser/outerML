"""Narrated explainer video of the Cramer-Rao limit (about 75 s, 1280x720): a toy track in the r-z view (6 layers, PS z error
1.47 mm/sqrt12, 2S 50.25 mm/sqrt12), what J is, many toy measurements and their fitted z0, the limit sqrt((J^T V^-1 J)^-1) on top
of that spread, multiple scattering widening both, and the best model against the limit (plots/best_pt.json). The toy is linear
(z = z0 + r cot theta), so the generalised least-squares fit meets the limit exactly. Narration: macOS 'say' (Samantha); video:
matplotlib + ffmpeg. Writes video/limit_explainer.mp4.

Run from outerML (numpy + matplotlib, macOS say, ffmpeg):  python hls4ml/reco-final/limit_video.py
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

HERE = Path(__file__).resolve().parent
OUT = HERE / "video" / "limit_explainer.mp4"
FPS = 24
PS, S2, ORANGE, GREEN, INK = "#0072B2", "#CC79A7", "#D55E00", "#009E73", "#222222"
R = np.array([23.0, 36.0, 51.0, 68.0, 88.0, 108.0])  # cm, barrel layers
SIG = np.array([1.467, 1.467, 1.467, 50.25, 50.25, 50.25]) / math.sqrt(12)  # mm along z: PS macro-pixel, 2S strip
COL = [PS] * 3 + [S2] * 3
J = np.column_stack([np.ones(6), R / 100])  # d(hit z)/d(z0 [mm]), d(hit z)/d(cot theta x 100 [mm per cm... per unit])
TH0 = 3.0e-3  # rad per kink, a low-momentum track
KINK_R = np.r_[3.0, R[:-1]]  # beam pipe + every layer but the last


def scat_cov():
    """covariance of the hit z from one Gaussian kink of width TH0 at each KINK_R (displacement th * (r_i - r_k) * 10 mm/cm)"""
    D = np.clip(R[:, None] - KINK_R[None, :], 0, None) * 10 * TH0
    return D @ D.T


V0 = np.diag(SIG ** 2)
V1 = V0 + scat_cov()
lim = lambda V: math.sqrt(np.linalg.inv(J.T @ np.linalg.inv(V) @ J)[0, 0])


def toys(V, n, seed, scatter):
    rng = np.random.default_rng(seed)
    W = np.linalg.inv(V)
    A = np.linalg.inv(J.T @ W @ J) @ J.T @ W
    out = []
    for _ in range(n):
        path = np.zeros(6)
        if scatter:
            th = rng.normal(0, TH0, len(KINK_R))
            path = (np.clip(R[:, None] - KINK_R[None, :], 0, None) * 10 * th).sum(1)
        z = path + rng.normal(0, SIG)
        out.append((path, z, A @ z))
    return out


T0, T1 = toys(V0, 600, 1, False), toys(V1, 600, 2, True)
L0, L1 = lim(V0), lim(V1)
BEST = json.loads((HERE / "plots" / "best_pt.json").read_text())

SCENES = [
    ("title", "How good can a track fit possibly be? The Cramer Rao limit gives the answer.", ""),
    ("hits", "Here is one track, seen from the side. Each layer measures where it crossed, with an error. Small in the inner pixel "
             "layers, large in the outer strip layers.", "Each hit: a position and an error (V)"),
    ("J", "Shift the track's z zero, and every hit moves by the same amount. Tilt it, and the outer hits move more. These "
          "sensitivities form the matrix J.", "J: how far each hit moves when a track parameter moves"),
    ("toys", "Now repeat the measurement many times. The hits land somewhere slightly different each time, so the fitted track "
             "wobbles, and the fitted z zero spreads out. That spread is the resolution.", "Repeat the measurement: the fitted z0 spreads out"),
    ("limit", "The limit predicts this spread without fitting anything. Combine J with the hit errors V, invert, and take the square "
              "root. No unbiased fit of these hits can be narrower, and a good fit sits right on it.",
     "The limit predicts the spread: no unbiased fit can be narrower"),
    ("scatter", "At low momentum, the material kicks the track at every layer. Those kicks add to V, so the spread and the limit "
                "both get wider.", "Scattering adds to V: wider spread, wider limit"),
    ("ours", "Our best model sits on this limit for d zero and p T, and within about ten percent for the other parameters above "
             "thirty G e V. The limit assumes Gaussian errors, so it says nothing about rare, large errors: the tails.",
     "Best model vs the limit (12,126 muon test tracks)"),
]


def narrate(tmp, scenes=None):
    """one aiff per scene -> durations; padded wav per scene -> one narration track (stubs_video.py passes its own scenes)"""
    durs, wavs = [], []
    for k, (key, text, _) in enumerate(scenes or SCENES):
        a, w = tmp / f"s{k}.aiff", tmp / f"s{k}.wav"
        subprocess.run(["say", "-v", "Samantha", "-r", "170", "-o", str(a), text], check=True)
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(a)],
                                 capture_output=True, text=True, check=True).stdout)
        D = math.ceil((d + 1.0) * FPS) / FPS
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(a), "-af", f"apad=whole_dur={D}", "-ar", "44100", "-ac", "1", str(w)],
                       check=True)
        durs.append(D)
        wavs.append(w)
    (tmp / "list.txt").write_text("".join(f"file '{w}'\n" for w in wavs))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), str(tmp / "voice.wav")], check=True)
    return durs, tmp / "voice.wav"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, ls=":", color="0.8")
    ax.set_axisbelow(True)


def track_axes(ax, ylim=22):
    ax.set(xlim=(-3, 115), ylim=(-ylim, ylim), xlabel="radius r [cm]", ylabel="z − true z [mm]")
    for r, c in zip(R, COL):
        ax.axvline(r, color=c, lw=1, alpha=0.35)
    ax.text(R[1], ylim * 0.92, "pixel (PS) layers", color=PS, ha="center", fontsize=12)
    ax.text(R[4], ylim * 0.92, "strip (2S) layers", color=S2, ha="center", fontsize=12)
    style(ax)


def hist(ax, vals, sig, color, label, n):
    ax.hist(vals[:n], bins=np.linspace(-4, 4, 33), color=color, alpha=0.45, edgecolor=color, orientation="horizontal",
            density=True, label=label)
    ax.set(ylim=(-4, 4), xlim=(0, 0.75), xlabel="share of fits", ylabel="fitted z0 − true z0 [mm]")
    style(ax)


def draw(fig, key, u, cap):
    fig.clf()
    if key == "title":
        fig.text(0.5, 0.58, "The Cramér-Rao limit", ha="center", fontsize=44, color=INK)
        fig.text(0.5, 0.45, "the best any fit can do with these hits", ha="center", fontsize=24, color="0.35")
        return
    if key == "ours":
        axs = fig.subplots(1, 5, gridspec_kw=dict(left=0.06, right=0.98, top=0.78, bottom=0.2, wspace=0.35))
        lab = dict(d0="d0 [µm]", z0="z0 [mm]", phi="φ [mrad]", pt="pT [% of pT]", eta="η [10⁻⁴]")
        k = max(1, int(round(u * 5 * 1.6)))
        for ax, t in zip(axs, ("d0", "z0", "phi", "pt", "eta")):
            b, lm = BEST[t]["best"], BEST[t]["limit"]
            x = np.arange(5)
            ax.plot(x, lm, "--", color="black", lw=1.8, label="limit")
            ax.plot(x[:k], b[:k], "o-", color=ORANGE, lw=2.4, label="best model")
            ax.set(title=lab[t], ylim=(0, 1.1 * max(b + lm)), xticks=x)
            ax.set_xticklabels(["<30", "30–65", "65–100", "100–135", "≥135"], rotation=35, fontsize=10)
            style(ax)
        axs[0].set_ylabel("1σ resolution")
        fig.text(0.52, 0.06, "true pT [GeV]", ha="center", fontsize=12)
        axs[0].legend(frameon=False, loc="upper right", fontsize=11)
        fig.text(0.5, 0.9, cap, ha="center", fontsize=20, color=INK)
        return
    ax = fig.add_axes([0.07, 0.17, 0.6, 0.66])
    hx = fig.add_axes([0.75, 0.17, 0.22, 0.66])
    fig.text(0.5, 0.9, cap, ha="center", fontsize=20, color=INK)
    track_axes(ax)
    rr = np.linspace(0, 112, 50)
    if key == "hits":
        ax.plot(rr, 0 * rr, color=INK, lw=2, label="true track")
        n = min(6, int(u * 8))
        for i in range(n):
            ax.errorbar(R[i], 0, yerr=SIG[i], fmt="o", color=COL[i], ms=7, capsize=6, lw=2.5)
        hx.axis("off")
    elif key == "J":
        ax.plot(rr, 0 * rr, color=INK, lw=1.5, alpha=0.4)
        half = u < 0.5
        s = math.sin(math.pi * (u * 2 % 1))  # 0 -> 1 -> 0 in each half
        shift = (6 * s * np.ones_like(rr)) if half else (6 * s * rr / 100)
        dz = (6 * s * np.ones(6)) if half else (6 * s * R / 100)
        ax.plot(rr, shift, color=ORANGE, lw=2.5, label="moved track")
        for i in range(6):
            ax.annotate("", xy=(R[i], dz[i]), xytext=(R[i], 0), arrowprops=dict(arrowstyle="->", color=COL[i], lw=2.2))
            ax.plot(R[i], 0, "o", color=COL[i], ms=7)
        ax.text(3, -18, "change z0: every hit moves the same" if half else "change the tilt: outer hits move more", fontsize=15, color=ORANGE)
        hx.axis("off")
    elif key in ("toys", "limit", "scatter"):
        T, Lm = (T1, L1) if key == "scatter" else (T0, L0)
        n = len(T) if key == "limit" else max(1, int(u * len(T)))
        for path, z, p in T[max(0, n - 12):n]:
            ax.plot(rr, p[0] + p[1] * rr / 100, color=ORANGE, lw=1.2, alpha=0.35)
        path, z, p = T[n - 1]
        if key == "scatter":
            ax.plot(np.r_[0, KINK_R, R[-1]], np.r_[0, 0, path], color=INK, lw=2, label="scattered true path")
        else:
            ax.plot(rr, 0 * rr, color=INK, lw=2)
        for i in range(6):
            ax.errorbar(R[i], z[i], yerr=SIG[i], fmt="o", color=COL[i], ms=6, capsize=4, lw=2)
        ax.plot(rr, p[0] + p[1] * rr / 100, color=ORANGE, lw=2.6, label="fitted track")
        ax.legend(frameon=False, loc="lower left", fontsize=12)
        if key == "scatter":
            hist(hx, np.array([t[2][0] for t in T0]), L0, "0.6", "no scattering", len(T0))
        hist(hx, np.array([t[2][0] for t in T]), Lm, ORANGE, "fits" if key != "scatter" else "with scattering", n)
        if key in ("limit", "scatter"):
            y = np.linspace(-4, 4, 200)
            for L_, c in ((L0, "black"),) if key == "limit" else ((L0, "0.4"), (L1, "black")):
                hx.plot(np.exp(-0.5 * (y / L_) ** 2) / (L_ * math.sqrt(2 * math.pi)), y, "--", color=c, lw=2)
            hx.text(0.36, -3.6, f"limit {L0:.2f} mm" if key == "limit" else f"limit {L1:.2f} mm\n(was {L0:.2f})", fontsize=12)
        if key == "limit":
            im = plt.imread(HERE / "plots" / "f_crlb.png")
            fa = fig.add_axes([0.08, 0.02, 0.58, 0.1])
            fa.imshow(im)
            fa.axis("off")


def main():
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        durs, voice = narrate(tmp)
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
    print("wrote", OUT, f"{sum(durs):.1f} s", f"limit {L0:.3f} mm, with scattering {L1:.3f} mm")


if __name__ == "__main__":
    main()
