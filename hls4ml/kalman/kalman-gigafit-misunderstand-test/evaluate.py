"""manual-gigafitter: runs/*.{json,npz} -> results.json
Per (placement cfg, hidden, lr): the seed with the lowest holdout loss; test errors on gun17 (beam: z0, phi, pT, eta from g17_0; free: d0 from g17_1), then the 0-DSP LUT
(kf-holistic report.lut: median training error per charge sign, |eta| 0.2, |c| octile, keys from the improved KF's parameters) trained on that run's training errors.
1 sigma per cell (parameter x region x pT bin), paired-bootstrap W/T/L (kf-holistic report.boot, B = NB) against the improved KF + LUT (cfg 0 + LUT), seed spread,
train / holdout loss, Cramer-Rao limit per cell (kf-limit results.json, L4 = stated stub errors, L4m = measured).  Run through run.sh (RI_PROCS)."""
import glob
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import report as HR

HERE = Path(__file__).resolve().parent
PT, BINS, REG, s68 = HR.PT, HR.BINS, HR.REG, HR.s68
PAR = ("d0", "z0", "phi", "pt", "eta")
NB = 400
NAME = re.compile(r"(?P<cfg>\w+?)_(?P<t>d0|z0|phi|pt|eta)_(?P<h>[0-9x]+)_lr(?P<lr>[0-9.e-]+)_s(?P<s>\d+)$")
LIM = json.load(open(HERE.parents[0] / "reco" / "kf-limit" / "results.json"))


def runs():
    out = []
    for f in glob.glob(str(HERE / "runs" / "*.json")):
        m = NAME.match(Path(f).stem)
        if m and os.path.exists(f[:-5] + ".npz"):
            r = json.load(open(f))
            out.append(dict(m.groupdict(), path=f[:-5], hold_loss=r["hold_loss"], train_loss=r["train_loss"], test_loss=r["test_loss"], mults=r["mults"],
                            test_s68=r["test_s68"], hold_s68=r["hold_s68"]))
    return out


def data():
    D = {}
    for mode, te, tr in (("beam", "g17_0", "tr_0"), ("free", "g17_1", "w_1")):
        a, b = np.load(HERE / "data" / f"{te}.npz"), np.load(HERE / "data" / f"{tr}.npz")
        D[mode] = dict(pt=a["pt"], eta=a["eta"], p=a["p_kf"], p_tr=b["p_kf"])
    return D


def model(rs, D):
    """best-seed runs of one model (dict target -> run list) -> test errors with LUT, info"""
    E, info = {}, {}
    for t, cand in rs.items():
        best = min(cand, key=lambda r: r["hold_loss"])
        z = np.load(best["path"] + ".npz")
        d = D["free" if t == "d0" else "beam"]
        lut = HR.lut(z["train_e"], d["p_tr"][z["train_idx"]], d["p"])
        E[t] = HR.corrected(z["test_e"], lut, t)
        sp = [float(s68(HR.corrected(np.load(r["path"] + ".npz")["test_e"], lut, t))) for r in cand]  # seed spread, best seed's LUT
        info[t] = dict(seed=best["s"], lr=best["lr"], hold_loss=best["hold_loss"], train_loss=best["train_loss"], mults=best["mults"], seeds_s68_all=sp,
                       hold_losses=[r["hold_loss"] for r in cand], raw_s68_all=best["test_s68"])
    return E, info


def table(E, D):
    out = {}
    for t, e in E.items():
        d = D["free" if t == "d0" else "beam"]
        for g in REG:
            for b in range(len(BINS)):
                out[f"{t}|{g}|{BINS[b]}"] = s68(e[HR.cell_mask(d, g, b)])
    return out


_G = {}


def task(args):
    name, ref = args
    rng = np.random.default_rng(7)
    E, R, D = _G["E"][name], _G["E"][ref], _G["D"]
    cnt, cells = {"W": 0, "T": 0, "L": 0}, {}
    per = {t: {"W": 0, "T": 0, "L": 0} for t in E}
    for t in E:
        if t not in R:
            continue
        d = D["free" if t == "d0" else "beam"]
        for g in REG:
            for b in range(len(BINS)):
                m = HR.cell_mask(d, g, b)
                x = HR.boot(E[t][m], R[t][m], rng)
                v = HR.verdict(x) if np.isfinite(x[0]) else "T"  # cells: 4 regions (all, barrel, transition, endcap) x 7 pT bins, as kf-nn
                cnt[v] += 1
                per[t][v] += 1
                cells[f"{t}|{g}|{BINS[b]}"] = v
    return name, ref, cnt, per, cells


def main():
    HR.NB = NB
    D = data()
    R = runs()
    groups = {}
    for r in R:
        groups.setdefault((r["cfg"], r["h"], r["lr"]), {}).setdefault(r["t"], []).append(r)
    E, info, rows = {}, {}, {}
    for (cfg, h, lr), rs in sorted(groups.items()):
        name = f"{cfg}|{h}|{lr}"
        E[name], info[name] = model(rs, D)
        rows[name] = table(E[name], D)
    # raw improved KF (no LUT)
    for t in PAR:
        r = [x for x in R if x["cfg"] == "0" and x["t"] == t]
        if r:
            E.setdefault("kf_raw", {})[t] = np.load(r[0]["path"] + ".npz")["test_e"]
    rows["kf_raw"] = table(E["kf_raw"], D)
    _G.update(E=E, D=D)
    ref = "0|16x16|0.003"
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        out = p.map(task, [(n, ref) for n in E if n != ref])
    wtl = {n: dict(all=c, per=pp, cells=cl) for n, _, c, pp, cl in out}
    lim = {k: dict(L4=v["lim"]["L4"], L4m=v["lim"]["L4m"]) for mode in ("beam", "free") for k, v in LIM[mode]["cells"].items() if (k.startswith("d0|") == (mode == "free"))}  # d0: free mode, rest: beam mode
    res = dict(ref=ref, rows=rows, info=info, wtl=wtl, limit=lim, n=dict(beam=len(D["beam"]["pt"]), free=len(D["free"]["pt"])),
               n_cell={f"{g}|{BINS[b]}|{mode}": int(HR.cell_mask(D[mode], g, b).sum()) for mode in D for g in REG for b in range(len(BINS))})
    Path(HERE / "results.json").write_text(json.dumps(res, default=float))
    for n in sorted(wtl):
        c = wtl[n]["all"]
        print(f"{n:24s} W/T/L {c['W']}/{c['T']}/{c['L']}  " + "  ".join(f"{t} {v['W']}/{v['T']}/{v['L']}" for t, v in wtl[n]["per"].items()))


if __name__ == "__main__":
    main()
