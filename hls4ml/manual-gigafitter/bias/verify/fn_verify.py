"""independent check of evaluate_fixed_nets.py (no import of it or of evaluate.py). Run: bash ../run.sh verify/fn_verify.py  (cwd bias)"""
import json
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parents[1]
M = B.parent
PAR = ("d0", "z0", "phi", "pt", "eta")
SETN = {t: "test_prompt" if t == "z0" else "test_disp" for t in PAR}
PT = (0, 30, 65, 100, 135, np.inf)
REG = {"all": lambda e: np.ones(len(e), bool), "barrel": lambda e: np.abs(e) < 0.9, "transition": lambda e: (np.abs(e) >= 0.9) & (np.abs(e) < 1.6), "endcap": lambda e: np.abs(e) >= 1.6}
S = range(1, 6)
NB = 2000


def s68(x, ax=-1):
    q = np.percentile(x, [15.87, 84.13], axis=ax)
    return (q[1] - q[0]) / 2


def rp(base, c, t, s):
    d = M / "runs" if base == "plain" else B / "runs"
    return np.load(d / (f"{c}_{t}_16x16_lr0.003_s{s}.npz" if base == "plain" else f"{base}_{c}_{t}_16x16_lr0.003_s{s}.npz"))


def rows(t):
    R, chk = {}, {}
    for b in ("plain", "fix", "fixrm"):
        R[b] = rp(b, 0, t, 1)["test_e"].astype(np.float64)
        own = np.stack([rp(b, 3, t, s)["test_e"].astype(np.float64) for s in S])  # the runs' own corrected errors (not base + nn)
        nn = np.stack([rp(b, 3, t, s)["test_nn3"].astype(np.float64) for s in S])
        for s in S:
            R[f"{b}+{s}"] = own[s - 1]
        R[f"{b}+M"] = own.mean(0)
        R[f"{b}+M_add"] = R[b] + nn.mean(0)
        chk[f"{b}_seed_corrections_min_pairwise_maxdiff"] = float(min(np.abs(nn[i] - nn[j]).max() for i in range(5) for j in range(i + 1, 5)))
        chk[f"{b}_M_vs_M_add_maxdiff"] = float(np.abs(R[f"{b}+M"] - R[f"{b}+M_add"]).max())
        if t == "pt":  # realizable: pT' = pT_fit / (1 - c/100) instead of adding c in % of true pT
            for s in S:
                R[f"{b}+{s}_real"] = 100 * ((1 + R[b] / 100) / (1 - nn[s - 1] / 100) - 1)
            R[f"{b}+M_real"] = 100 * ((1 + R[b] / 100) / (1 - nn.mean(0) / 100) - 1)
    fx = np.load(B / "data" / f"fix_{SETN[t]}_reco.npz")
    j = PAR.index(t)
    chk["plain_run_vs_fixed_fit_e_plain_max"] = float(np.abs(R["plain"] - fx["e_plain"][:, j]).max())
    chk["fix_run_vs_fixed_fit_max"] = float(np.abs(R["fix"] - fx["e_fix"][:, j]).max())
    chk["fixrm_run_vs_fixed_fit_max"] = float(np.abs(R["fixrm"] - fx["e_fixrm"][:, j]).max())
    chk["n"] = {k: int(len(v)) for k, v in R.items() if k in ("plain", "fix", "fixrm", "plain+M")}
    chk["nonfinite"] = {k: int((~np.isfinite(v)).sum()) for k, v in R.items()}
    return R, chk


def work(t):
    D = np.load(M / "data" / f"{SETN[t]}.npz")
    pt, eta = D["pt"], D["eta"]
    R, chk = rows(t)
    out = dict(chk=chk, s68={k: float(s68(v)) for k, v in R.items()},
               s68_pt={k: [float(s68(v[(pt >= PT[i]) & (pt < PT[i + 1])])) for i in range(5)] for k, v in R.items() if "_real" not in k})
    # all-track bootstrap, my own rng
    rng = np.random.default_rng(424242)
    ix = rng.integers(0, len(pt), (NB, len(pt)))
    bs = {k: s68(R[k][ix]) for k in ("plain", "fix", "fixrm", "plain+M", "fix+M", "fixrm+M")}
    ci = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    out["ci_own_rng"] = {f"{X} - {Y}": ci(bs[X] - bs[Y]) for X, Y in (("plain", "plain+M"), ("fix", "fix+M"), ("fixrm", "fixrm+M"), ("fix", "plain+M"), ("fixrm", "plain+M"), ("fixrm+M", "plain+M"))}
    # cells: (a) their crc32 stream, (b) my rng; verdict of X - Y
    pairs = [("fixrm+M", "plain+M"), ("fix+M", "fix"), ("plain+M", "plain"), ("fix", "plain+M")] + [(f"fixrm+{s}", f"plain+{s}") for s in S] + [(f"fix+{s}", "fix") for s in S]
    cnt = {k: {p: {"W": 0, "T": 0, "L": 0} for p in map(str, pairs)} for k in ("crc", "own")}
    ncell = []
    rng2 = np.random.default_rng(99)
    for g in REG:
        for b in range(5):
            m = REG[g](eta) & (pt >= PT[b]) & (pt < PT[b + 1])
            n = int(m.sum())
            ncell.append((g, b, n))
            for kind, r in (("crc", np.random.default_rng(zlib.crc32(f"{t}|{g}|{b}".encode()))), ("own", rng2)):
                if n < 20:
                    for p in pairs:
                        cnt[kind][str(p)]["T"] += 1
                    continue
                jx = r.integers(0, n, (NB, n))
                need = {x for p in pairs for x in p}
                w = {k: s68(R[k][m][jx]) for k in need}
                for X, Y in pairs:
                    lo, hi = np.percentile(w[X] - w[Y], [2.5, 97.5])
                    cnt[kind][str((X, Y))]["W" if hi < 0 else ("L" if lo > 0 else "T")] += 1
    out["cells"] = cnt
    out["ncell_min"] = min(ncell, key=lambda x: x[2])
    out["ncell_below20"] = [c for c in ncell if c[2] < 20]
    return t, out


if __name__ == "__main__":
    with Pool(5) as p:
        res = dict(p.map(work, PAR))
    json.dump(res, open(B / "verify" / "fn_verify.json", "w"), indent=1)
    for t, o in res.items():
        print(t, json.dumps(o["chk"]))
        print(t, {k: round(v, 4) for k, v in o["s68"].items()})
        print(t, "cells min", o["ncell_min"], "below20", o["ncell_below20"])
        print(t, "ci", o["ci_own_rng"])
