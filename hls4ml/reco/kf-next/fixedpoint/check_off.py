"""quantisation off vs the float rows of boxcheap/out/bk_{MODE}_fin.npz (row 0 = K4c port, row 1 = K4 RTS, row 2 = B1): max |difference| per parameter.  usage: check_off.py MODE SPEC [limit]  (row 0 of out/fp_MODE_SPEC[_nLIMIT].npz = float)"""
import sys
import numpy as np
mode = sys.argv[1]
lim = f"_n{sys.argv[3]}" if len(sys.argv) > 3 else ""
d = np.load(f"out/fp_{mode}_{sys.argv[2]}{lim}.npz", allow_pickle=True)
b = np.load(f"../boxcheap/out/bk_{mode}_fin.npz", allow_pickle=True)
n = len(d["evt"])
assert np.array_equal(d["evt"], b["evt"][:n])
ms = list(d["modes"])
names = ["c", "eta", "phi", "d0", "z0"]
for c in (0, 1):
    if f"res{c}" not in d.files:
        continue
    for mname, row in (("k4c", 0), ("rts", 1), ("b1", 2)):
        if mname not in ms:
            continue
        a, r = d[f"res{c}"][:, 0, ms.index(mname)], b[f"res{c}"][:n, row]
        ok = np.isfinite(a).all(1) & np.isfinite(r).all(1)
        df = np.abs(a - r)[ok]
        df[:, 2] = np.minimum(df[:, 2], 2 * np.pi - df[:, 2])
        print(f"coll {c} {mname}: {ok.sum()}/{n} compared, NaN pattern equal {np.array_equal(np.isfinite(a).all(1), np.isfinite(r).all(1))}; max|diff| " + ", ".join(f"{k} {v:.3g}" for k, v in zip(names, df.max(0))) + "; 99.9 pct " + ", ".join(f"{v:.2g}" for v in np.percentile(df, 99.9, axis=0)))
