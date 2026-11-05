"""Are the per-hit offsets cheap on the FPGA? FastFit's Kasa step already has, per hit, x, y, r^2 = x^2 + y^2 and the
coefficients a, b, c of x^2 + y^2 + a x + b y + c = 0, plus R; its z step has each hit's arc length s_i, z0 and tan(lambda).
  xy offset: eps_i = r_i^2 + a x_i + b y_i + c = (d_i + R)^2 - R^2 = 2 R d_i + d_i^2, so d_i ~ eps_i / (2R)   (2 multiplies + 1 by 1/(2R))
  z offset : z_i - (z0 + tan(lambda) s_i)                                                                       (1 multiply)
-> 4 multiplies per hit, 24 per track, ceil(24 * 22 / 108) = 5 DSP. Checks the shortcut against the exact offsets on the test tracks.

Run from outerML:
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/features_cost.py
"""
import json
from pathlib import Path

import numpy as np

from hitfeat import raw_hits
from pipeline import build_hit_groups
from run_full_study import CSV

HERE = Path(__file__).resolve().parent


def main():
    va = np.load(HERE.parent / "hits-signal" / "data" / "split.npz")["test"]
    raw = raw_hits(CSV).astype(np.float64)[va]
    G = build_hit_groups()
    diff = []
    for row in raw:
        h = np.array([[row[g["x"]], row[g["y"]]] for g in G if row[g["mask"]] > 0.5])
        A = np.column_stack([h[:, 0], h[:, 1], np.ones(len(h))])
        a, b, c = np.linalg.lstsq(A, -(h ** 2).sum(1), rcond=None)[0]
        xc, yc = -a / 2, -b / 2
        R = np.sqrt(xc * xc + yc * yc - c)
        exact = np.hypot(h[:, 0] - xc, h[:, 1] - yc) - R
        eps = (h ** 2).sum(1) + a * h[:, 0] + b * h[:, 1] + c
        diff.append(1e4 * (eps / (2 * R) - exact))
    d = np.abs(np.concatenate(diff))
    out = dict(n_hits=int(len(d)), median_um=float(np.median(d)), p99_um=float(np.percentile(d, 99)), max_um=float(d.max()),
               multiplies_per_track=24, dsp=int(np.ceil(24 * 22 / 108)))
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "features_cost.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
