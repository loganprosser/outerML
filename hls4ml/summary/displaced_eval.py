"""d0 nets trained on a flat d0 prior (every track shifted by U(-2, 2) mm, small-NN/z0d0_64x64/displace.py), so they
must MEASURE d0 instead of leaning on 'd0 is ~0'. Evaluated in fixed point on
  displaced: the 12,126 held-out tracks, shifted the same way (different deltas from training: same rng, other rows)
  prompt   : the same 12,126 tracks unshifted (true d0 ~ 9 um wide)
Writes plots/displaced_{scatter,resolution}.{pdf,png}, tables/displaced.tex.

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/summary/displaced_eval.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "small-NN" / "z0d0_64x64"
sys.path.insert(0, str(RUNS)), sys.path.insert(0, str(RUNS.parent))
from analyze import FIXED, forward  # noqa: E402
from train import load  # noqa: E402

W = 2000
CONFIGS = [("ff_only", "8x8"), ("ff_only", "16x16"), ("ff_only", "64x64"), ("ff_hitfeat", "8x8"), ("ff_hitfeat", "16x16"), ("ff_hitfeat", "64x64")]
SEEDS = (42, 1337, 2024)
NICE = {"ff_only": "5 FastFit", "ff_hitfeat": "FastFit + hit features"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2


def slope(p, t):
    return np.cov(p, t)[0, 1] / np.var(t, ddof=1)


def samples(inputs):
    ad, _, vd, bd = load("direct", inputs, cols=[3], displace=W)
    ap, _, vp, _ = load("direct", inputs, cols=[3])
    assert (vd == vp).all()
    xp = (ap["x_full"][vp] - bd.x_mean) / bd.x_std  # prompt tracks, standardized with the displaced-training stats
    return dict(bundle=bd, eta=ap["abs_eta"][vp], pt=ap["pt_gev"][vp],
                disp=dict(x=bd.x_val.double().numpy(), true=1e4 * ad["y_truth"][vd, 3], ff=1e4 * ad["fast_fit_raw"][vd, 3]),
                prompt=dict(x=xp.astype(np.float64), true=1e4 * ap["y_truth"][vp, 3], ff=1e4 * ap["fast_fit_raw"][vp, 3]))


def predict(sd, b, x):
    mu, _ = forward(sd, x, FIXED)
    return (mu[:, 0] * b.y_std[0] + b.y_mean[0]) * 1e4  # direct target: fast part of d0 is zeroed


def main():
    data = {i: samples(i) for i in ("ff_only", "ff_hitfeat")}
    res, keep = {}, {}
    for inputs, arch in CONFIGS:
        D = data[inputs]
        for seed in SEEDS:
            sd = torch.load(RUNS / "results" / f"nll_direct_{arch}_{inputs}_d0_disp{W}_seed{seed}.pt")
            row = {}
            for k in ("disp", "prompt"):
                p, t = predict(sd, D["bundle"], D[k]["x"]), D[k]["true"]
                barrel = D["eta"] < 0.9
                row |= {f"{k}_slope": slope(p, t), f"{k}_r": np.corrcoef(p, t)[0, 1], f"{k}_core": s68(p - t),
                        f"{k}_core_barrel": s68(p[barrel] - t[barrel]), f"{k}_rmse": np.sqrt(np.mean((p - t) ** 2))}
                if seed == 42:
                    keep[(inputs, arch, k)] = p
            res.setdefault((inputs, arch), []).append(row)
        m = {k: np.mean([r[k] for r in res[(inputs, arch)]]) for k in res[(inputs, arch)][0]}
        print(f"{inputs:10} {arch:6} " + " ".join(f"{k} {v:.3g}" for k, v in m.items()))
    # FastFit and predict-0 references on the same tracks
    ref = {}
    for k in ("disp", "prompt"):
        t, f = data["ff_only"][k]["true"], data["ff_only"][k]["ff"]
        barrel = data["ff_only"]["eta"] < 0.9
        ref[k] = dict(slope=slope(f, t), r=np.corrcoef(f, t)[0, 1], core=s68(f - t), core_barrel=s68(f[barrel] - t[barrel]),
                      rmse=np.sqrt(np.mean((f - t) ** 2)), zero_rmse=np.sqrt(np.mean(t ** 2)))
        print("FastFit", k, {a: round(b, 3) for a, b in ref[k].items()})

    # table
    lines = []
    for k, label in (("disp", "displaced"), ("prompt", "prompt")):
        R = ref[k]
        lines.append(f"{label} & FastFit & {R['slope']:.2f} & {R['r']:.3f} & {R['core']:.1f} & {R['core_barrel']:.1f} \\\\")
        for inputs, arch in CONFIGS:
            rr = res[(inputs, arch)]
            mean = lambda q: np.mean([r[f"{k}_{q}"] for r in rr])
            lines.append(f"{label} & {arch.replace('x', '×')} NN, {NICE[inputs]} & {mean('slope'):.2f} & {mean('r'):.3f} & "
                         f"{mean('core'):.1f} & {mean('core_barrel'):.1f} \\\\")
        lines.append(r"\midrule")
    (HERE / "tables" / "displaced.tex").write_text("\n".join(lines[:-1]).replace("×", r"$\times$") + "\n")

    # scatter: displaced (wide) and prompt (zoom), FastFit vs best small net
    best = ("ff_hitfeat", "16x16")
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2))
    for a, k, lim, name, pred in ((ax[0], "disp", W, "FastFit, displaced", data["ff_only"]["disp"]["ff"]),
                                  (ax[1], "disp", W, "16×16 NN, displaced", keep[best + ("disp",)]),
                                  (ax[2], "prompt", 40, "FastFit, prompt", data["ff_only"]["prompt"]["ff"]),
                                  (ax[3], "prompt", 40, "16×16 NN, prompt", keep[best + ("prompt",)])):
        t = data["ff_only"][k]["true"]
        a.hist2d(t, np.clip(pred, -1.0 * lim, lim), bins=70, range=[[-lim, lim], [-lim, lim]], cmap="Blues", cmin=1,
                 norm=matplotlib.colors.LogNorm(), rasterized=True)
        a.plot([-lim, lim], [-lim, lim], "k--", lw=0.6)
        a.set_aspect("equal")
        a.set_title(f"{name}\nslope {slope(pred, t):.2f}, r {np.corrcoef(pred, t)[0, 1]:.2f}", fontsize=6.5)
        a.set_xlabel(r"true $d_0$ [$\mu$m]", fontsize=7)
        a.set_ylabel(r"predicted $d_0$ [$\mu$m]", fontsize=7)
        a.tick_params(labelsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "plots" / "displaced_scatter.pdf", dpi=200)
    fig.savefig(HERE / "plots" / "displaced_scatter.png", dpi=150)
    plt.close(fig)

    # core resolution vs |eta| on the prompt tracks: measuring nets vs FastFit vs the prompt-trained ('shrink') net
    eta = data["ff_only"]["eta"]
    t = data["ff_only"]["prompt"]["true"]
    prompt_trained = np.load(RUNS / "results" / "nll_direct_8x8_ff_only_split_seed42_val.npz")["pred_um"][:, 0]
    edges = np.round(np.arange(0, 2.61, 0.2), 2)
    mid = (edges[:-1] + edges[1:]) / 2
    fig, a = plt.subplots(figsize=(7.2, 2.8))
    for pred, lab, fmt in ((data["ff_only"]["prompt"]["ff"], "FastFit", "o--"),
                           (keep[("ff_only", "8x8", "prompt")], "8×8 NN, trained flat-d0 (measures)", "s-"),
                           (keep[best + ("prompt",)], "16×16 NN + hit features, trained flat-d0", "D-"),
                           (prompt_trained, "8×8 NN, trained prompt (shrinks to 0)", "^:"),
                           (np.zeros_like(t), "predict 0", "k:")):
        y = [s68(pred[(eta >= lo) & (eta < hi)] - t[(eta >= lo) & (eta < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
        a.plot(mid, y, fmt, ms=3.5, lw=1.2, label=lab)
    a.set_yscale("log")
    a.set_xlabel(r"true $|\eta|$")
    a.set_ylabel(r"core width of $d_0$ error [$\mu$m]")
    a.set_title("Prompt test tracks: what each $d_0$ output really resolves", fontsize=8)
    a.legend(fontsize=6.5, frameon=False, ncol=2)
    a.grid(True, which="both", ls=":", color="0.85")
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "displaced_resolution.pdf")
    fig.savefig(HERE / "plots" / "displaced_resolution.png", dpi=150)


if __name__ == "__main__":
    main()
