"""Paired bootstrap (300 resamples of the test tracks) of the 1sigma ratio variant / variant 2 for z0, eta, d0. Uses run_c_params.npz.
Run from outerML: PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-edges ../venv/bin/python hls4ml/reco/reco-edges/boot.py"""
import numpy as np
import run_c as C
Z = np.load(C.ed.HERE / "run_c_params.npz"); truth = Z["truth"]; good = Z["good"]
P = [Z[f"p{i}"] for i in range(len(C.VARS))]
err = lambda p: {"d0": 1e4 * (p[:, 3] - truth[:, 3]), "z0": 10 * (p[:, 4] - truth[:, 4]), "eta": 1e4 * (p[:, 1] - truth[:, 1])}
E = [err(p) for p in P]
s68 = lambda x: np.diff(np.percentile(x, [15.87, 84.13]))[0] / 2
# subsets
bar = np.abs(truth[:, 1]) < 0.9
res = C.one  # unused
import json
out = json.load(open(C.ed.HERE / "run_c.json"))
hc = np.zeros(len(truth), bool)
# recompute coarse-overlap flag cheaply from H: any coarse-class extra in the track
for k, t in enumerate(C.test_rows):
    rows = np.arange(C.start[t], C.start[t + 1])
    hc[k] = any(H_ok and C.coarse_of.get(int(r), False) for r, H_ok in ((r, C.H["kind"][r] == 1 and C.H["cat"][r] == 0 and C.ok[r]) for r in rows))
subsets = {"all": good, "barrel": good & bar, "coarse-overlap tracks": good & hc, "coarse-overlap, barrel": good & hc & bar}
rng = np.random.default_rng(1)
for s, m in subsets.items():
    idx = np.flatnonzero(m)
    for v in range(2, len(C.VARS)):
        row = []
        for q in ("d0", "z0", "eta"):
            r = []
            for _ in range(300):
                b = rng.choice(idx, len(idx))
                r.append(s68(E[v][q][b]) / s68(E[1][q][b]))
            row.append(f"{q} {np.mean(r):.3f}+-{np.std(r):.3f}")
        print(f"{s:24s} N={len(idx):5d} {C.VARS[v]:46s} ratio to variant 2: " + " | ".join(row))
