"""Cost of the final pipeline with reco-study/lin.py's model: 150 multiplies per measurement per Gauss-Newton step + 60 per 5x5 solve,
DSP = ceil(mults x 22 / 108)  (22 tracks per 108 clocks, lin.py N_TRK/CYCLES).  Measurements per track are counted from the muons (official stubs, + bend pseudo-hits).
Usage: cost.py TAGS ROW     (e.g. cost.py final "P2 pre-kink 0.08 at 8cm")
Prints mean/percentile measurements per track and DSPs for: lin.py model on measurements (stub hits + pseudo-hits); G with the kink priors counted as extra measurements."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MULS_PER_HIT, MULS_SOLVE, N_TRK, CYCLES = 150, 60, 22, 108


def dsp(n_meas, steps, removal):
    return math.ceil((MULS_PER_HIT * n_meas + MULS_SOLVE) * (steps + (1 if removal else 0)) * N_TRK / CYCLES)


def main():
    tags, row = sys.argv[1], sys.argv[2]
    nst, nh = [], []
    for n in "AB":
        f = np.load(HERE / f"hol_{n}_{tags}.npz")
        i = list(f["rows"]).index(row)
        for c in (0, 1):
            ok = f["nst"][:, c] >= 3
            nst.append(f["nst"][ok, c])
            nh.append(f["nh"][ok, c, i])
    nst, nh = np.concatenate(nst), np.concatenate(nh)
    out = dict(row=row, stubs_mean=float(nst.mean()), stubs_p95=float(np.percentile(nst, 95)), stubs_max=int(nst.max()),
               meas_mean=float(nh.mean()), meas_p95=float(np.percentile(nh, 95)), meas_max=int(nh.max()), dsp={})
    for steps, rem in ((2, 0), (3, 0), (2, 1), (3, 1)):
        for lab, n in (("mean", out["meas_mean"]), ("p95", out["meas_p95"]), ("max", out["meas_max"])):
            out["dsp"][f"{steps} steps{' + removal' if rem else ''}, {lab} {math.ceil(n)} meas"] = dsp(math.ceil(n), steps, rem)
            out["dsp"][f"{steps} steps{' + removal' if rem else ''}, {lab}, kink priors counted as measurements ({math.ceil(2 * n - 1)})"] = dsp(math.ceil(2 * n - 1), steps, rem)
    print(json.dumps(out, indent=1))
    (HERE / "cost.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
