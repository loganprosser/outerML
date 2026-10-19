"""XGBoost d0 + z0 at FPGA-comparable sizes, same split/inputs/targets as train.py.

d0: truth d0 directly (squared error); z0: truth - FastFit z0 (the nll_direct NN's
targets), pseudo-Huber with a 1 mm slope: one training track has FastFit z0 off by 2 m
and squared-error trees chase it (z0 RMSE 18 mm vs 0.6 mm on the FastFit-only inputs).
Size sweep over (trees, depth); learning rate chosen per size on a 10% carve-out
of the training set (never on the validation set).

  ../../SimToRecoDL/venv/bin/python z0d0_64x64/bdt.py --export   # torch venv: dump arrays
  ../codex/.venv/bin/python z0d0_64x64/bdt.py [--ff-only]        # xgboost venv: sweep
  ... bdt.py --ff-only --big   # larger sizes -> bdt_sweep_ff_big.json
  ... bdt.py [--ff-only] --importance   # refit 200x4 only, refresh its importance entry
--ff-only blanks the 30 hit columns so the trees see only the 5 FastFit parameters.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NPZ = HERE / "results" / "bdt_inputs.npz"
TREES, DEPTHS, LRS = (25, 50, 100, 200, 400), (2, 3, 4, 5, 6), (0.05, 0.1, 0.2, 0.4)
BIG = [(t, d) for t in (800, 1600) for d in (4, 6, 8)] + [(100, 8), (400, 8)]  # --big: past the chip budget
VU13P_LUT = 1_728_000
GROUPS = {f"hit{k}": list(range(5 * (k - 1), 5 * k)) for k in range(1, 7)}
GROUPS.update({f"FF {n}": [30 + i] for i, n in enumerate(("c", "eta", "phi", "d0", "z0"))})


def export():
    from train import load
    arrays, tr, va, _ = load("direct")
    np.savez_compressed(NPZ, x=arrays["x_full"], d0=arrays["y_truth"][:, 3] * 1e4,
                        z0_res=arrays["residual"][:, 4] * 1e4, ff_z0=arrays["fast_fit_raw"][:, 4] * 1e4,
                        abs_eta=arrays["abs_eta"], train=tr, val=va,
                        x_mean=arrays["x_full"][tr].mean(0), x_std=arrays["x_full"][tr].std(0))


def lut_estimate(trees, depth, width=18):
    """ponytail: rough conifer-style LUT count (+-2x), not a synthesis result.
    Per tree: (2^D - 1) threshold comparators (~W/2 LUT each), a 2^D:1 leaf mux
    (~W*(2^D-1)/3 LUT), one W-bit adder in the sum tree (~W LUT). Zero DSPs.
    Fully pipelined at II=1, so ONE instance serves all ~22 tracks in 108 cycles."""
    nodes = 2 ** depth - 1
    return trees * (nodes * width / 2 + nodes * width / 3 + width)


def quantize_std(x, mean, std, w=18, i=10):
    """Same input format as the NN: standardize, then ap_fixed<18,10> (floor, saturate)."""
    step = 2.0 ** (i - w)
    z = np.clip(np.floor((x - mean) / std / step) * step, -2.0 ** (i - 1), 2.0 ** (i - 1) - step)
    return z * std + mean


def importance(models, xv, d0, z0_res, repeats=5):
    """Permutation importance per input group when the group is shuffled: d0 RMSE increase,
    z0 median |error| increase (z0 RMSE is set by a few outlier tracks), both in um."""
    rng = np.random.default_rng(1)
    rmse = lambda m, xx, y: np.sqrt(np.mean((m.predict(xx) - y) ** 2))
    med = lambda m, xx, y: np.median(np.abs(m.predict(xx) - y))
    base = {"d0": rmse(models["d0"], xv, d0), "z0": med(models["z0"], xv, z0_res)}
    out = {}
    for g, cols in GROUPS.items():
        inc = {"d0": [], "z0": []}
        for _ in range(repeats):
            xp = xv.copy()
            xp[:, cols] = xv[rng.permutation(len(xv))][:, cols]  # shuffle the group jointly
            inc["d0"].append(rmse(models["d0"], xp, d0) - base["d0"])
            inc["z0"].append(med(models["z0"], xp, z0_res) - base["z0"])
        out[g] = {k: float(np.mean(v)) for k, v in inc.items()}
    return out


def main():
    import xgboost as xgb
    d = np.load(NPZ)
    x, tr, va = d["x"].copy(), d["train"], d["val"]
    ff_only = "--ff-only" in sys.argv
    if ff_only:
        x[:, :30] = 0.0
    rng = np.random.default_rng(0)
    inner = rng.permutation(tr)
    fit_idx, sel_idx = inner[len(tr) // 10:], inner[:len(tr) // 10]
    # Fixed point: train AND evaluate on quantized inputs, so split thresholds sit on the same
    # grid as the data (as conifer casts thresholds to the input type). Quantizing only the
    # eval inputs flips exact-valued features (hit masks at 1.0) across their float thresholds.
    std = np.where(d["x_std"] < 1e-8, 1.0, d["x_std"])
    xq = quantize_std(x, d["x_mean"], std)
    truth_z0 = d["ff_z0"][va] + d["z0_res"][va]
    out = []
    big = "--big" in sys.argv
    lrs = (0.01, 0.02) + LRS if big else LRS  # many trees may want a smaller step
    sizes = [(200, 4)] if "--importance" in sys.argv else BIG if big else itertools.product(TREES, DEPTHS)
    for trees, depth in sizes:
        row = dict(trees=trees, depth=depth, luts=lut_estimate(trees, depth))
        preds, models = {}, {}
        for name, y in (("d0", d["d0"]), ("z0", d["z0_res"])):
            loss = dict(objective="reg:pseudohubererror", huber_slope=1000.0) if name == "z0" else {}

            def fit(lr, idx, xx=x):
                return xgb.XGBRegressor(n_estimators=trees, max_depth=depth, learning_rate=lr, tree_method="hist",
                                        n_jobs=2, random_state=0, **loss).fit(xx[idx], y[idx])
            sel = [np.sqrt(np.mean((fit(lr, fit_idx).predict(x[sel_idx]) - y[sel_idx]) ** 2)) for lr in lrs]
            lr = lrs[int(np.argmin(sel))]
            models[name] = model = fit(lr, tr)
            preds[name] = model.predict(x[va])
            preds[name + "_q"] = fit(lr, tr, xq).predict(xq[va])
            row[f"{name}_lr"] = lr
        for k in ("", "_q"):
            e0 = preds["d0" + k] - d["d0"][va]
            ez = d["ff_z0"][va] + preds["z0" + k] - truth_z0
            row[f"d0_rmse{k}"] = float(np.sqrt(np.mean(e0 ** 2)))
            row[f"d0_r{k}"] = float(np.corrcoef(preds["d0" + k], d["d0"][va])[0, 1])
            row[f"z0_med{k}"] = float(np.median(np.abs(ez)))
            row[f"z0_rmse{k}"] = float(np.sqrt(np.mean(ez ** 2)))
        for band, (lo, hi) in (("barrel", (0, .9)), ("transition", (.9, 2.2)), ("endcap", (2.2, 2.8))):
            m = (d["abs_eta"][va] >= lo) & (d["abs_eta"][va] < hi)
            row[f"d0_rmse_{band}"] = float(np.sqrt(np.mean((preds["d0"] - d["d0"][va])[m] ** 2)))
        if (trees, depth) == (200, 4):
            row["importance"] = importance(models, x[va], d["d0"][va], d["z0_res"][va])
        out.append(row)
        print(f"T{trees:3d} D{depth} LUT~{row['luts']/1e3:6.1f}k ({100*row['luts']/VU13P_LUT:4.1f}%)  "
              f"d0 {row['d0_rmse']:.2f} (q {row['d0_rmse_q']:.2f}) r {row['d0_r']:.3f} | "
              f"z0 med {row['z0_med']:.1f} (q {row['z0_med_q']:.1f}) rmse {row['z0_rmse']:.0f}", flush=True)
    if "--importance" in sys.argv:  # refresh only the importance entry of an existing sweep
        path = HERE / "results" / f"bdt_sweep{'_ff' if ff_only else ''}.json"
        rows = json.loads(path.read_text())
        next(r for r in rows if (r["trees"], r["depth"]) == (200, 4))["importance"] = out[0]["importance"]
        path.write_text(json.dumps(rows, indent=1))
        return
    (HERE / "results" / f"bdt_sweep{'_ff' if ff_only else ''}{'_big' if big else ''}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE)), sys.path.insert(0, str(HERE.parent))
    export() if "--export" in sys.argv else main()
