"""manual-gigafitter: pT 1 sigma of the NN3 configurations as trained (correction c added to the error in % of TRUE pT, gf.py e + s_ref*o3, which needs
the true pT) against the same correction applied as a realizable estimate pT' = pT_fit / (1 - c/100) (exact when c = -e). -> pt_realizable.json
16x16, lr 3e-3, every seed; all |eta|, all pT and per pT group. Run through run.sh."""
import glob
import json

import numpy as np

import evaluate as EV

D = np.load(EV.HERE / "data" / f"{EV.SET['pt']}.npz")
D = dict(pt=D["pt"], eta=D["eta"])
out = {}
for cfg in ("3", "13", "23", "123"):
    rows = {}
    for f in sorted(glob.glob(str(EV.HERE / "runs" / f"{cfg}_pt_16x16_lr0.003_s*.npz"))):
        r = np.load(f)
        e, c = r["test_e"].astype(np.float64), r["test_nn3"].astype(np.float64)
        real = 100 * ((1 + (e - c) / 100) / (1 - c / 100) - 1)
        s = f.rsplit("_s", 1)[1][:-4]
        rows[s] = {k: dict(all=EV.s68(x), **{b: EV.s68(x[EV.cell_mask(D, "all", i)]) for i, b in enumerate(EV.BINS)}) for k, x in (("as_trained", e), ("realizable", real))}
    out[cfg] = dict(seeds=rows, mean={k: {b: float(np.mean([v[k][b] for v in rows.values()])) for b in ["all", *EV.BINS]} for k in ("as_trained", "realizable")})
    m = out[cfg]["mean"]
    print(cfg, len(rows), "seeds  all:", round(m["as_trained"]["all"], 3), "->", round(m["realizable"]["all"], 3), " per group:",
          [f"{m['as_trained'][b]:.3f}->{m['realizable'][b]:.3f}" for b in EV.BINS])
json.dump(out, open(EV.HERE / "pt_realizable.json", "w"), indent=1)
