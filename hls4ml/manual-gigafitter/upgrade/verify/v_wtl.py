"""verifier: own cells + paired bootstrap (own rng, own code) for key comparisons; overall 1 sigma of every row; per-cell track counts.
Run: bash ../run.sh verify/v_wtl.py   (cwd upgrade/)"""
import json
from multiprocessing import Pool

import numpy as np

MAN = "../"
PAR = ("d0", "z0", "phi", "pt", "eta")
SET = {t: "test_prompt" if t == "z0" else "test_disp" for t in PAR}
PT = (0, 30, 65, 100, 135, np.inf)
REG = {"all": (0, 99), "barrel": (0, 0.9), "transition": (0.9, 1.6), "endcap": (1.6, 99)}
NB = 2000


def s68(x, axis=-1):
    return np.diff(np.percentile(x, [15.87, 84.13], axis=axis), axis=0)[0] / 2


def masks(D):
    out = {}
    for t in PAR:
        d = D[SET[t]]
        ae = np.abs(d["eta"])
        for g, (lo, hi) in REG.items():
            for b in range(5):
                out[(t, g, b)] = (ae >= lo) & (ae < hi) & (d["pt"] >= PT[b]) & (d["pt"] < PT[b + 1])
    return out


def boot(a, b, seed):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 20:
        return "T"
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(a), (NB, len(a)))
    ds = s68(a[ix]) - s68(b[ix])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return "W" if hi < 0 else ("L" if lo > 0 else "T")


def job(args):
    na, sa, nb, sb = args
    A, B = _E[na][sa], _E[nb][sb]
    c = {"W": 0, "T": 0, "L": 0}
    for i, (k, m) in enumerate(_M.items()):
        c[boot(A[k[0]][m], B[k[0]][m], 1000 * i + 17 * sa + sb + 99)] += 1
    return args, c


_E, _M = {}, {}


def main():
    D = {n: dict(np.load(f"{MAN}data/{n}.npz")) for n in ("test_prompt", "test_disp")}
    F, R = np.load("fits.npz"), np.load("ref.npz")
    for v in ("U0", "U1", "U2", "U2L", "U3", "U4", "U4b"):
        _E[v] = {0: {t: F[f"{SET[t]}|{v}|e"][:, i] for i, t in enumerate(PAR)}}
    _E["R2chosen"] = {0: {t: R["test_disp|R2chosen|e"][:, i] for i, t in enumerate(PAR)}}
    for cfg, lab in (("2", "NN2"), ("123", "all3")):
        _E[lab] = {s: {t: np.load(f"{MAN}runs/{cfg}_{t}_16x16_lr0.003_s{s}.npz")["test_e"].astype(np.float64) for t in PAR} for s in range(1, 6)}
    _M.update(masks(D))
    out = {"cell_counts": sorted(int(m.sum()) for m in _M.values())[:6], "n_cells": len(_M),
           "tracks": {n: len(D[n]["pt"]) for n in D}, "same_pt_eta_prompt_disp": bool(np.array_equal(D["test_prompt"]["pt"], D["test_disp"]["pt"]) and np.array_equal(D["test_prompt"]["eta"], D["test_disp"]["eta"]))}
    out["overall"] = {n: {t: float(np.mean([s68(e[t][np.isfinite(e[t])]) for e in d.values()])) for t in PAR} for n, d in _E.items()}
    out["counts"] = {n: {t: [len(e[t]) for e in d.values()] for t in PAR} for n, d in _E.items()}
    jobs = [("U2", 0, "U0", 0), ("U3", 0, "U0", 0), ("U1", 0, "U0", 0), ("U4b", 0, "U0", 0)] + [(v, 0, "NN2", s) for v in ("U2", "U3", "U1", "U0") for s in range(1, 6)] + \
           [("NN2", s, "U0", 0) for s in range(1, 6)]
    with Pool(16) as p:
        res = dict(p.map(job, jobs))
    out["wtl"] = {f"{a}{sa}|{b}{sb}": c for (a, sa, b, sb), c in res.items()}
    for v in ("U2", "U3", "U1", "U0"):
        out["wtl"][f"{v} vs NN2 mean"] = {k: float(np.mean([res[(v, 0, "NN2", s)][k] for s in range(1, 6)])) for k in "WTL"}
    out["wtl"]["NN2 vs U0 mean"] = {k: float(np.mean([res[("NN2", s, "U0", 0)][k] for s in range(1, 6)])) for k in "WTL"}
    json.dump(out, open("verify/v_wtl.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("cell_counts", "n_cells", "tracks", "same_pt_eta_prompt_disp", "overall")}, indent=0))
    print(json.dumps(out["wtl"]))


if __name__ == "__main__":
    main()
