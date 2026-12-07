"""verifier (study B nets on U2): own code, reads per-track run outputs directly.
Run (cwd upgrade/): CUDA_VISIBLE_DEVICES= bash run.sh verify/v_nets.py > verify/v_nets.log"""
import glob
import json
import os
import re
from multiprocessing import Pool

import numpy as np

PAR = ("d0", "z0", "phi", "pt", "eta")
SET = {t: "test_prompt" if t == "z0" else "test_disp" for t in PAR}
PT = (0, 30, 65, 100, 135, np.inf)
REG = {"all": (0, 99), "barrel": (0, 0.9), "transition": (0.9, 1.6), "endcap": (1.6, 99)}
NB = 2000
NAME = re.compile(r"(?P<cfg>\w+?)_(?P<t>d0|z0|phi|pt|eta)_16x16_lr0.003_s(?P<s>\d+)$")


def s68(x):
    x = x[np.isfinite(x)]
    return float(np.diff(np.percentile(x, [15.87, 84.13]))[0] / 2) if len(x) >= 20 else np.nan


def s68w(x):
    return np.diff(np.percentile(x, [15.87, 84.13], axis=-1), axis=0)[0] / 2


_M, _E = {}, {}


def boot(a, b, seed):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 20:
        return "T"
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(a), (NB, len(a)))
    ds = s68w(a[ix]) - s68w(b[ix])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return "W" if hi < 0 else ("L" if lo > 0 else "T")


def job(args):
    na, nb = args
    A, B = _E[na], _E[nb]
    c = {"W": 0, "T": 0, "L": 0}
    per = {t: {"W": 0, "T": 0, "L": 0} for t in PAR}
    for i, (k, m) in enumerate(_M.items()):
        v = boot(A[k[0]][m], B[k[0]][m], 31337 + 7 * i)
        c[v] += 1
        per[k[0]][v] += 1
    return args, dict(all=c, per=per)


def main():
    out = {}
    D = {n: dict(np.load(f"../data/{n}.npz")) for n in ("test_prompt", "test_disp")}
    for t in PAR:
        d = D[SET[t]]
        ae = np.abs(d["eta"])
        for g, (lo, hi) in REG.items():
            for b in range(5):
                _M[(t, g, b)] = (ae >= lo) & (ae < hi) & (d["pt"] >= PT[b]) & (d["pt"] < PT[b + 1])
    out["tracks"] = {n: len(D[n]["pt"]) for n in D}
    out["nonempty_cells"] = int(sum(m.sum() >= 20 for m in _M.values()))
    # run inventory
    runs = {}
    for f in sorted(glob.glob("runs/*.json")):
        st = os.path.basename(f)[:-5]
        m = NAME.match(st)
        assert m, st
        j = json.load(open(f))
        z = np.load(f[:-5] + ".npz")
        e = z["test_e"].astype(np.float64)
        runs[st] = dict(cfg=m["cfg"], t=m["t"], s=int(m["s"]), j_cfg=j["cfg"], j_t=j["target"], j_s=j["seed"], j_lr=j["lr"], j_h=j["hidden"], variant=j["variant"],
                        steps=j["steps"], last_curve_step=j["curve"][-1][0] if j["curve"] else None, ncurve=len(j["curve"]), skipped=j["skipped"], n=len(e),
                        nonfinite=int((~np.isfinite(e)).sum()), test_s68_json=j["test_s68"], test_s68_mine=s68(e), hold_loss=j["hold_loss"], mults=j["mults"], nhits=j["nhits"],
                        test_bad=j.get("test_bad"), npz_keys=sorted(z.files))
        _E[("run", m["cfg"], m["t"], int(m["s"]))] = e
    out["runs"] = runs
    # reference rows, own loading
    F, RF = np.load("fits.npz"), np.load("../recipe/recipe_fits.npz")
    out["recipe_keys"] = sorted(RF.files)[:60]
    E = {}
    for v in ("U0", "U2", "U3"):
        E[v] = {t: F[f"{SET[t]}|{v}|e"][:, i].astype(np.float64) for i, t in enumerate(PAR)}
    for v in ("U2F", "U3F"):
        E[v] = {t: RF[f"{SET[t]}|{v}|e"][:, i].astype(np.float64) for i, t in enumerate(PAR)}
    if f"test_disp|U2|e" in RF.files:  # alignment of recipe_fits with fits.npz
        out["recipe_U2_vs_fits_U2_maxabs"] = {t: float(np.nanmax(np.abs(RF[f"{SET[t]}|U2|e"][:, i] - F[f"{SET[t]}|U2|e"][:, i]))) for i, t in enumerate(PAR)}
    for s in range(1, 6):
        E[f"U0NN2_s{s}"] = {t: np.load(f"../runs/2_{t}_16x16_lr0.003_s{s}.npz")["test_e"].astype(np.float64) for t in PAR}
    for cfg, lab in (("2", "NN2"), ("123", "A3")):
        for s in range(1, 6):
            E[f"{lab}_s{s}"] = {t: _E[("run", cfg, t, s)] for t in PAR}
        E[f"{lab}_mean"] = {t: np.mean([_E[("run", cfg, t, s)] for s in range(1, 6)], 0) for t in PAR}
    E["U0NN2_mean"] = {t: np.mean([E[f"U0NN2_s{s}"][t] for s in range(1, 6)], 0) for t in PAR}
    out["lengths"] = {k: {t: len(v[t]) for t in PAR} for k, v in E.items()}
    out["nonfinite"] = {k: {t: int((~np.isfinite(v[t])).sum()) for t in PAR} for k, v in E.items()}
    out["s68_all"] = {k: {t: s68(v[t]) for t in PAR} for k, v in E.items()}
    # per-track correlation of each net with U2 (alignment check)
    out["corr_with_U2"] = {k: {t: float(np.corrcoef(*[x[np.isfinite(E["U2"][t]) & np.isfinite(v[t])] for x in (E["U2"][t], v[t])])[0, 1]) for t in PAR}
                           for k, v in E.items() if k.startswith(("NN2", "A3"))}
    # 1 sigma on the common finite subset of U2, U3, U2F, U3F and the nets
    common = {t: np.all([np.isfinite(E[k][t]) for k in E], 0) for t in PAR}
    out["common_n"] = {t: int(common[t].sum()) for t in PAR}
    out["s68_common"] = {k: {t: s68(v[t][common[t]]) for t in PAR} for k, v in E.items()}
    # pT: per-cell s68 and median vs U2 for the pT gain question
    out["pt_cells"] = {k: {f"{g}|{b}": (s68(E[k]["pt"][_M[("pt", g, b)]]), float(np.nanmedian(E[k]["pt"][_M[("pt", g, b)]])) if _M[("pt", g, b)].sum() else None)
                           for g in REG for b in range(5)} for k in ("U2", "U3", "U2F", "NN2_mean", "A3_mean", "NN2_s1")}
    # cells below limit
    L = json.load(open("results_upgrade.json"))["rows"]["limit"]["s68"]
    bins = ["0-30", "30-65", "65-100", "100-135", ">=135"]
    def below(v):
        n = 0
        for (t, g, b), m in _M.items():
            lim = L.get(f"{t}|{g}|{bins[b]}")
            x = s68(v[t][m])
            if lim is not None and np.isfinite(lim) and np.isfinite(x) and x < lim:
                n += 1
        return n
    out["below_limit"] = {k: below(v) for k, v in E.items()}
    _E.clear()
    _E.update(E)
    jobs = [("NN2_mean", "U2"), ("A3_mean", "U3"), ("A3_mean", "U2"), ("NN2_mean", "U3"), ("A3_mean", "U2F")] + [(f"NN2_s{s}", "U3") for s in range(1, 6)] + [(f"NN2_s{s}", "U2") for s in range(1, 6)] + [("U2F", "U0NN2_s%d" % s) for s in range(1, 6)]
    with Pool(int(os.environ.get("VP", 20))) as p:
        out["wtl"] = {f"{a}|vs|{b}": r for (a, b), r in p.imap_unordered(job, jobs)}
    json.dump(out, open("verify/v_nets.json", "w"), default=float, indent=0)
    print("done", flush=True)


if __name__ == "__main__":
    main()
