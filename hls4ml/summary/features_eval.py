"""Which extra track information helps the measuring-mode d0 net? Flat +-2 mm d0 prior nets (batch 12) on FastFit +
hitfeat + one trackfeat.py group (kernel maps, fit quality + z residuals, leave-one-out d0, Taubin fit; hit radii leak the synthetic shift, see trackfeat.py),
3 seeds, fixed point. Plus group permutation importance on the all-clean-features net (displaced test tracks).
Writes tables/features.json (plotted by hls4ml/deck/make_deck_plots.py: features_scan.png, features_importance.png).

Run from outerML (torch venv):
  PYTHONPATH=small-NN ../SimToRecoDL/venv/bin/python hls4ml/summary/features_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from displaced_eval import RUNS, SEEDS, W, s68, samples  # noqa: E402
from analyze import FIXED, forward  # noqa: E402
from train import INPUT_SETS  # noqa: E402
from trackfeat import COLS as TF_COLS  # noqa: E402

SETS = ["ff_only", "ff_kernel", "ff_hitfeat", "hf_kernel", "hf_fitq_zres", "hf_loo", "hf_taubin", "hf_clean"]
ARCHS = ["8x8", "16x16", "32x32"]
GROUPS = {"FastFit": list(range(30, 35)), "hit residuals": list(range(35, 41)), "triplet sub-fits": list(range(41, 47)),
          "n hits": [47], **{f"tf {g}": c for g, c in TF_COLS.items() if g != "geom"}}  # radii: untestable here


def core(sd, b, x, true, barrel, slope=False):
    mu, _ = forward(sd, x, FIXED)
    p = (mu[:, 0] * b.y_std[0] + b.y_mean[0]) * 1e4
    e = p - true
    return (s68(e), s68(e[barrel])) + ((np.cov(p, true)[0, 1] / np.var(true, ddof=1),) if slope else ())


def main():
    rows = []
    for inputs in SETS:
        D = samples(inputs)
        b, barrel = D["bundle"], D["eta"] < 0.9
        for arch in ARCHS:
            names = [f"nll_direct_{arch}_{inputs}_d0_disp{W}_seed{s}.pt" for s in SEEDS]
            if not all((RUNS / "results" / n).exists() for n in names):
                print("missing", inputs, arch)
                continue
            # leak guard: an honest measuring net has prompt slope ~0.6-0.75; one that reads the synthetic shift ~0.1
            m = np.array([[*core(sd, b, D["disp"]["x"], D["disp"]["true"], barrel), *core(sd, b, D["prompt"]["x"], D["prompt"]["true"], barrel, True)]
                          for sd in (torch.load(RUNS / "results" / n) for n in names)])
            rows.append(dict(inputs=inputs, arch=arch, n_in=len(INPUT_SETS[inputs]), mean=m.mean(0).tolist(), sd=m.std(0).tolist()))
            print(f"{inputs:13} {arch:6} n_in {len(INPUT_SETS[inputs]):2}  disp {m[:, 0].mean():.2f}±{m[:, 0].std():.2f} / "
                  f"barrel {m[:, 1].mean():.2f}±{m[:, 1].std():.2f}   prompt {m[:, 2].mean():.2f} / {m[:, 3].mean():.2f}  slope {m[:, 4].mean():.2f}")
            assert m[:, 4].mean() > 0.4, f"{inputs} {arch}: prompt slope {m[:, 4].mean():.2f}, the net reads the synthetic shift"

    # permutation importance: shuffle one group's columns across tracks (displaced test), 3 seeds x 3 shuffles
    D = samples("hf_clean")
    b, barrel, cols = D["bundle"], D["eta"] < 0.9, INPUT_SETS["hf_clean"]
    imp = {}
    for arch in ("32x32",):
        sds = [torch.load(RUNS / "results" / f"nll_direct_{arch}_hf_clean_d0_disp{W}_seed{s}.pt") for s in SEEDS]
        base = np.mean([core(sd, b, D["disp"]["x"], D["disp"]["true"], barrel) for sd in sds], 0)
        rng = np.random.default_rng(0)
        for g, gc in GROUPS.items():
            j = [cols.index(c) for c in gc]
            d = []
            for sd in sds:
                for _ in range(3):
                    x = D["disp"]["x"].copy()
                    x[:, j] = x[rng.permutation(len(x))][:, j]
                    d.append(np.array(core(sd, b, x, D["disp"]["true"], barrel)) - base)
            imp[g] = np.mean(d, 0).tolist()
            print(f"importance {g:18} +{imp[g][0]:.2f} / barrel +{imp[g][1]:.2f} um")
    (HERE / "tables" / "features.json").write_text(json.dumps(dict(rows=rows, importance=imp, importance_base=base.tolist()), indent=1))


if __name__ == "__main__":
    main()
