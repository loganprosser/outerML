"""Re-evaluate every finished run in runs_tr/ against the CORRECTED truth.

The trained weights are fine; only evaluate_run's truth was wrong (the
double-standardization bug).  This reloads each checkpoint and rewrites
metrics.json with correct numbers.  sigma quality + band tables recomputed.

Run: ../../SimToRecoDL/venv/bin/python reeval_all.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tr_common import TRConfig, build_model, load_bundle, evaluate_run  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs_tr"


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bundle = load_bundle()

    # sanity: corrected truth matches raw truth on d0 (rotation-invariant)
    import numpy as np
    tp = bundle.truth_phys_val.numpy()
    raw = bundle.truth_raw_val
    maxdiff = np.abs(tp[:, 3] - raw[:, 3]).max() * 1e4
    print(f"sanity max|truth_rot_d0 - truth_raw_d0| = {maxdiff:.4f} um")
    assert maxdiff < 0.01, "truth reconstruction still wrong"

    for mfile in sorted(RUNS.glob("*/metrics.json")):
        name = mfile.parent.name
        m = json.loads(mfile.read_text())
        cfg = m["config"]
        tcfg = TRConfig(**cfg)
        model = build_model(tcfg).to(device)
        ckpt = torch.load(mfile.parent / "state.pt", map_location=device)
        model.load_state_dict(ckpt["final_state"])
        model.eval()
        metrics = evaluate_run(model, bundle, device)
        metrics.update({
            "name": name, "config": cfg,
            "n_params": m["n_params"], "n_macs": m["n_macs"],
            "best_epoch": m["best_epoch"], "best_val_loss": m["best_val_loss"],
            "train_seconds": m["train_seconds"],
        })
        # preserve any extra keys from the original metrics (e.g. "recipe")
        for k, v in m.items():
            metrics.setdefault(k, v)
        mfile.write_text(json.dumps(metrics, indent=2))
        sp = metrics.get("sigma_d0_spearman")
        sp_s = f"{sp:.3f}" if sp is not None else "--"
        print(f"[re-eval] {name:28s} d0rmse={metrics['d0_rmse_um']:8.2f} "
              f"med={metrics['d0_med_um']:6.2f} p99={metrics['d0_p99_um']:8.1f} "
              f"r={metrics['d0_r']:6.3f} sigSp={sp_s}", flush=True)


if __name__ == "__main__":
    main()
