"""The deck's nets retrained on reco hits (phi-frame/runs10_reco, deck frame, fixed point), as reco/reco-limits/limits.py picks them:
per net the learning rate with the best mean holdout NLL over its 10 seeds, then the first 3 seeds' holdout-calibrated fixed-point
predictions and sigmas on the reco test tracks. Writes data/reco_nets.npz: {t}_{tag}_{pred,sigma} [3, N] (float32), the target's units.

Run on lnx4555 from claude_autorun/outerML (the runs live there), then copy data/ back:
  ../venv/bin/python hls4ml/reco-final/extract_reco_nets.py
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "phi-frame" / "runs10_reco"
CHOSEN = dict(d0=("16x16", "ff_cl"), z0=("8x8", "ff_cl"), phi=("8x8", "ff_cl"), eta=("8x8", "ff_cl"), pt=("8x8", "ff_local"))


def main():
    out, meta = {}, {}
    for t, (size, feat) in CHOSEN.items():
        stem = RUNS / size / f"{t}_{feat}"
        files = list(RUNS.glob(f"{size}/{t}_{feat}_lr*_seed*.json"))
        lrs = sorted({re.search(r"_lr([\d.e-]+)_seed", f.name).group(1) for f in files})
        seeds = sorted({int(re.search(r"_seed(\d+)\.json", f.name).group(1)) for f in files})
        nll = {lr: np.mean([json.loads(Path(f"{stem}_lr{lr}_seed{sd}.json").read_text())["best_hold_nll"] for sd in seeds]) for lr in lrs}
        lr = min(nll, key=nll.get)
        rs = [np.load(f"{stem}_lr{lr}_seed{sd}.npz") for sd in seeds[:3]]
        for tag in ("prompt", "disp"):
            for k in ("pred", "sigma"):
                out[f"{t}_{tag}_{k}"] = np.array([r[f"{tag}_fixq_{k}_um"] for r in rs], np.float32)
        meta[t] = dict(size=size, inputs=feat, lr=lr, seeds=seeds[:3], of=len(seeds),
                       dsp=json.loads(Path(f"{stem}_lr{lr}_seed{seeds[0]}.json").read_text())["dsp"])
        print(t, meta[t], flush=True)
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data" / "reco_nets.npz", meta=json.dumps(meta), **out)


if __name__ == "__main__":
    main()
