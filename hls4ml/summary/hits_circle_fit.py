"""How big must a hits-only MLP be to learn the circle fit? Reads the batch-7 runs (float predictions, _val.npz):
  nll_ff_d0_<arch>_hits_only_d0_seed42 : target = FastFit's own d0 ("learn the circle fit")
  nll_direct_<arch>_hits_only_d0_seed42: target = true d0
12,126 held-out tracks of small-NN/data/filtered_particles_noEta.csv. Writes plots/hits_circle_fit.{pdf,png}.

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/summary/hits_circle_fit.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "small-NN" / "z0d0_64x64"
sys.path.insert(0, str(RUNS)), sys.path.insert(0, str(RUNS.parent))
from train import load  # noqa: E402

ARCHS = ["64x64", "256x128", "512x512x256", "1024x1024x512"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2


def main():
    arrays, tr, va, _ = load("direct")
    true = 1e4 * arrays["y_truth"][va, 3]
    ff = 1e4 * arrays["fast_fit_raw"][va, 3]
    barrel = arrays["abs_eta"][va] < 0.9
    rows = []
    for arch in ARCHS:
        row = dict(arch=arch)
        for target in ("ff_d0", "direct"):
            name = f"nll_{target}_{arch}_hits_only_d0_seed42"
            meta = json.loads((RUNS / "results" / f"{name}.json").read_text())
            pred = np.load(RUNS / "results" / f"{name}_val.npz")["pred_um"][:, 0]
            assert (np.load(RUNS / "results" / f"{name}_val.npz")["val_idx"] == va).all()
            row["params"] = meta["n_params"]
            if target == "ff_d0":
                row |= dict(r_vs_ff=np.corrcoef(pred, ff)[0, 1], copy_err=s68(pred - ff), copy_err_barrel=s68(pred[barrel] - ff[barrel]),
                            r_copy_vs_true=np.corrcoef(pred, true)[0, 1])
            else:
                row |= dict(r_vs_true=np.corrcoef(pred, true)[0, 1], r_vs_true_barrel=np.corrcoef(pred[barrel], true[barrel])[0, 1])
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    ref = dict(ff_core=s68(ff - true), ff_core_barrel=s68(ff[barrel] - true[barrel]), r_ff_true=np.corrcoef(ff, true)[0, 1])
    print("FastFit vs truth:", {k: round(v, 3) for k, v in ref.items()})

    p = [r["params"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a = ax[0]
    a.plot(p, [r["copy_err"] for r in rows], "o-", color="C0", label="all tracks")
    a.plot(p, [r["copy_err_barrel"] for r in rows], "s-", color="C1", label=r"barrel $|\eta|<0.9$")
    a.axhline(ref["ff_core"], color="C0", ls=":", lw=1)
    a.axhline(ref["ff_core_barrel"], color="C1", ls=":", lw=1)
    a.text(p[0], ref["ff_core"] * 1.08, "FastFit's own error vs truth (all)", fontsize=6.5, color="C0")
    a.text(p[0], ref["ff_core_barrel"] * 0.80, "(barrel)", fontsize=6.5, color="C1")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("NN parameters (hits-only MLP)")
    a.set_ylabel(r"core width of NN $-$ FastFit $d_0$ [$\mu$m]")
    a.set_title("Task 1: copy FastFit's $d_0$ from the hits", fontsize=8)
    a.legend(fontsize=7, frameon=False)
    a = ax[1]
    a.plot(p, [r["r_vs_true"] for r in rows], "o-", color="C3", label="hits-only NN, trained on true $d_0$")
    a.plot(p, [r["r_vs_true_barrel"] for r in rows], "s--", color="C3", label="  same, barrel")
    a.axhline(ref["r_ff_true"], color="0.5", ls=":", lw=1, label="FastFit $d_0$ itself")
    a.axhline(0.36, color="C4", ls="--", lw=1, label=r"8$\times$8 NN on the 5 FastFit numbers")
    a.set_xscale("log")
    a.set_ylim(-0.05, 0.6)
    a.set_xlabel("NN parameters (hits-only MLP)")
    a.set_ylabel(r"correlation with true $d_0$")
    a.set_title("Task 2: predict true $d_0$ from the hits", fontsize=8)
    a.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "hits_circle_fit.pdf")
    fig.savefig(HERE / "plots" / "hits_circle_fit.png", dpi=130)
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "hits_circle_fit.json").write_text(json.dumps(dict(rows=rows, ref=ref), indent=1))


if __name__ == "__main__":
    main()
