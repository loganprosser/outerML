"""Post-training fixed-point calibration. train.py sets the integer bits from the largest value seen in training; a few garbage
tracks (FastFit z0 off by up to 2 m) then cost the z0 nets ~6 fractional bits. Here, per net, the integer bits of the inputs and of
the activations are chosen on the HOLDOUT tracks (best core width of the d0 or z0 error; out-of-range values saturate), with the
same total widths (inputs/weights 18 bits, activations 20 bits, round-to-nearest). Test predictions with the chosen bits are added
to each run's npz as {prompt,disp}_fixq_{pred,sigma}_um; the chosen bits go to the json as int_bits_cal.

Run from outerML:
  ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/quantize.py [glob under runs/, default */*.json]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train import BITS, DATA as DATA_DIR, RUNS, SETS, forward_fx, ibits, target

HERE = Path(__file__).resolve().parent
s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2
DATA = {tag: dict(np.load(DATA_DIR / f"{tag}.npz")) for tag in ("hold_disp", "test_prompt", "test_disp")}  # in memory: forked Pool workers sharing one open npz corrupt each other's reads (Linux)


def true_err(m, d, mu):
    """error of the net's d0, or of FastFit + the net's correction, in the target's units (pt: to first order)"""
    return mu[:, 0] * m["y_std"] + m["y_mean"] - target(d, m["target"])


def one(path):
    m = json.loads(path.read_text())
    cols = SETS[m["inputs"]]
    W = [(np.array(w), np.array(b)) for w, b in m["weights"]]
    xm, xs = np.array(m["x_mean"]), np.array(m["x_std"])
    norm = lambda d: (d["X"][:, cols] - xm) / xs
    xh = norm(DATA["hold_disp"])
    wgt = ibits(max(np.abs(a).max() for wb in W for a in wb))
    best = None
    for inp in range(5, 10):
        for act in range(5, 16):
            ints = dict(inp=inp, wgt=wgt, act=act)
            c = s68(true_err(m, DATA["hold_disp"], forward_fx(W, xh, ints)[0]))
            if best is None or c < best[0]:
                best = (c, ints)
    ints = best[1]
    r = dict(np.load(path.with_suffix(".npz")))
    for tag in ("prompt", "disp"):
        mu, lv = forward_fx(W, norm(DATA[f"test_{tag}"]), ints)
        r[f"{tag}_fixq_pred_um"] = mu[:, 0] * m["y_std"] + m["y_mean"]
        r[f"{tag}_fixq_sigma_um"] = np.exp(np.clip(0.5 * lv[:, 0], -30, 30)) * m["y_std"]
    np.savez_compressed(path.with_suffix(".npz"), **r)
    m["int_bits_cal"] = ints
    path.write_text(json.dumps(m))
    return path.name, m["int_bits"], ints


def main():
    paths = sorted(RUNS.glob(sys.argv[1] if len(sys.argv) > 1 else "*/*.json"))  # e.g. "32x32/*.json"
    with Pool(12) as pool:
        out = pool.map(one, paths, chunksize=4)
    print(f"calibrated {len(out)} nets (total widths {BITS})")
    for name, old, new in out[:: max(1, len(out) // 12)]:
        print(f"  {name}: max-range {old} -> holdout-calibrated {new}")


if __name__ == "__main__":
    main()
