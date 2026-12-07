"""manual-gigafitter: runs/*.{json,npz} -> results.json
Per (placement cfg, hidden, lr): the seed with the lowest holdout loss; its test errors (d0, phi, pT, eta: test_disp; z0: test_prompt). No lookup table.
1 sigma per cell (parameter x |eta| region x pT group, the deck's groups), paired-bootstrap W/T/L (as kf-holistic report.boot, B = NB) against the plain fit
(cfg 0 = FastFit seed + 2 weighted Gauss-Newton steps, deck Step 4), seed spread, train / holdout loss.
Also the deck's Step 5 nets (W + small nets, reco-final/data/w_nets_opt.npz, 10-seed mean) on the same test tracks, as a reference row.  Run through run.sh."""
import glob
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RF = HERE.parent / "reco-final" / "data"
PAR = ("d0", "z0", "phi", "pt", "eta")
PT = (0, 30, 65, 100, 135, np.inf)
BINS = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(PT[:-1], PT[1:])]
REG = {"all": lambda e: np.ones(len(e), bool), "barrel": lambda e: np.abs(e) < 0.9, "transition": lambda e: (np.abs(e) >= 0.9) & (np.abs(e) < 1.6),
       "endcap": lambda e: np.abs(e) >= 1.6}  # as kf-holistic common.REG
NB = 400
NAME = re.compile(r"(?P<cfg>\w+?)_(?P<t>d0|z0|phi|pt|eta)_(?P<h>[0-9x]+)_lr(?P<lr>[0-9.e-]+)_s(?P<s>\d+)$")
SET = {t: "test_prompt" if t == "z0" else "test_disp" for t in PAR}


def s68(e):
    e = e[np.isfinite(e)]
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2) if len(e) >= 20 else np.nan


def boot(ea, eb, rng):
    """paired bootstrap of s68(a) - s68(b) over the same resampled tracks -> (diff, lo, hi), as kf-holistic report.boot"""
    ok = np.isfinite(ea) & np.isfinite(eb)
    ea, eb = ea[ok], eb[ok]
    n = len(ea)
    if n < 20:
        return np.nan, np.nan, np.nan
    ix = rng.integers(0, n, (NB, n))
    ds = s68w(ea[ix]) - s68w(eb[ix])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return s68(ea) - s68(eb), lo, hi


def s68w(x):
    return np.diff(np.percentile(x, [15.87, 84.13], axis=-1), axis=0)[0] / 2


def verdict(d):
    return "W" if d[2] < 0 else ("L" if d[1] > 0 else "T")


def cell_mask(d, g, b):
    return REG[g](d["eta"]) & (d["pt"] >= PT[b]) & (d["pt"] < PT[b + 1])


def runs():
    out = []
    for f in glob.glob(str(HERE / "runs" / "*.json")):
        m = NAME.match(Path(f).stem)
        if m and os.path.exists(f[:-5] + ".npz"):
            r = json.load(open(f))
            out.append(dict(m.groupdict(), path=f[:-5], **{k: r[k] for k in ("hold_loss", "train_loss", "test_loss", "mults", "test_s68", "hold_s68", "nhits")}))
    return out


def deck_step5():
    """deck Step 5 (W + nets, 10-seed mean) -> test errors in report units, as reco-final/make_plots.py"""
    WF, WN = np.load(RF / "w_fit.npz"), np.load(RF / "w_nets_opt.npz")
    E = {}
    for t, i in zip(PAR, range(5)):
        tag = "prompt" if t == "z0" else "disp"
        d = np.load(HERE.parents[0] / "fpga-config" / "data_reco" / f"test_{tag}.npz")
        assert np.allclose(WF[f"{tag}_ff"], d["X"][:, :5]), tag
        w, p = WF[f"{tag}_w"].astype(np.float64), WN[f"{t}_{tag}_pred_all"].astype(np.float64).mean(0)
        if t == "d0":
            E[t] = p - 1e4 * d["d0"]
            continue
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        y = dict(z0=lambda: 1e4 * (d["z0"] - d["X"][:, 4]), phi=lambda: 1e6 * wrap(d["phi_t"] - d["X"][:, 2]),
                 pt=lambda: 100 * (np.abs(d["c_t"] / d["X"][:, 0]) - 1), eta=lambda: 1e4 * (d["eta_t"] - d["X"][:, 1]))[t]()
        if t == "pt":
            E[t] = 100 * ((1 + y / 100) / ((1 + w[:, 3] / 100) * (1 + p / 100)) - 1)
        else:
            E[t] = (w[:, i] + p - y) * dict(z0=1e-3, phi=1e-3, eta=1.0)[t]
    meta = json.loads(str(WN["meta"]))
    return E, {t: dict(dsp=meta[t]["dsp_total"], size=meta[t]["size"]) for t in PAR}


def model(rs):
    E, info = {}, {}
    for t, cand in rs.items():
        best = min(cand, key=lambda r: r["hold_loss"])
        E[t] = np.load(best["path"] + ".npz")["test_e"].astype(np.float64)
        info[t] = dict(seed=best["s"], lr=best["lr"], hold_loss=best["hold_loss"], train_loss=best["train_loss"], mults=best["mults"], nhits=best["nhits"],
                       seeds_s68_all=[r["test_s68"] for r in cand], hold_losses=[r["hold_loss"] for r in cand])
    return E, info


def table(E, D):
    out = {f"{t}|{g}|{BINS[b]}": s68(e[cell_mask(D[SET[t]], g, b)]) for t, e in E.items() for g in REG for b in range(len(BINS))}
    return out | {f"{t}|{g}|all": s68(e[REG[g](D[SET[t]]["eta"])]) for t, e in E.items() for g in REG}


_G = {}


def task(args):
    name, ref = args
    rng = np.random.default_rng(7)
    E, R, D = _G["E"][name], _G["E"][ref], _G["D"]
    cnt, per, cells = {"W": 0, "T": 0, "L": 0}, {t: {"W": 0, "T": 0, "L": 0} for t in E}, {}
    for t in E:
        for g in REG:
            for b in range(len(BINS)):
                m = cell_mask(D[SET[t]], g, b)
                x = boot(E[t][m], R[t][m], rng)
                v = verdict(x) if np.isfinite(x[0]) else "T"
                cnt[v] += 1
                per[t][v] += 1
                cells[f"{t}|{g}|{BINS[b]}"] = v
    return name, cnt, per, cells


def main():
    D = {n: dict(np.load(HERE / "data" / f"{n}.npz", allow_pickle=False)) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    groups = {}
    for r in runs():
        groups.setdefault((r["cfg"], r["h"], r["lr"]), {}).setdefault(r["t"], []).append(r)
    E, info, rows = {}, {}, {}
    for (cfg, h, lr), rs in sorted(groups.items()):
        name = f"{cfg}|{h}|{lr}"
        E[name], info[name] = model(rs)
        rows[name] = table(E[name], D)
    E["deck5"], info["deck5"] = deck_step5()
    rows["deck5"] = table(E["deck5"], D)
    _G.update(E=E, D=D)
    ref = "0|16x16|0.003"
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        out = p.map(task, [(n, ref) for n in E if n != ref and set(E[n]) == set(PAR)])
    wtl = {n: dict(all=c, per=pp, cells=cl) for n, c, pp, cl in out}
    res = dict(ref=ref, bins=BINS, regions=list(REG), rows=rows, info=info, wtl=wtl,
               n_cell={f"{n}|{g}|{BINS[b]}": int(cell_mask(D[n], g, b).sum()) for n in D for g in REG for b in range(len(BINS))})
    Path(HERE / "results.json").write_text(json.dumps(res, default=float))
    for n in sorted(rows):
        r = rows[n]
        c = wtl.get(n, {}).get("all", {})
        print(f"{n:24s} " + " ".join(f"{t} {r.get(f'{t}|all|0-30', np.nan):.4g}/{r.get(f'{t}|all|>=135', np.nan):.4g}" for t in PAR)
              + (f"   W/T/L {c['W']}/{c['T']}/{c['L']}  " + " ".join(f"{t} {v['W']}/{v['T']}/{v['L']}" for t, v in wtl[n]["per"].items()) if c else ""))


if __name__ == "__main__":
    main()
