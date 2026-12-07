"""manual-gigafitter: seed-aware evaluate.py -> results_seeds.json   (run through run.sh; imports evaluate.py, does not change it)
Per (cfg, hidden, lr) group with all five targets, and for the deck (10 single seeds of learn_vars._deck_errors + the 10-seed mean of evaluate.deck_step5):
  per_seed[seed]: s68 and h95 per cell (keys '{t}|{region}|{bin}' and '{t}|{region}|all'), better/equal/worse (W/T/L) vs the plain fit (paired bootstrap, evaluate.boot, B = 400,
                  rng seeded by crc32 of (group, kind, seed)); hold_loss, train_loss per target
  across: mean / min / max over seeds of s68 per cell and of the better count (all cells, and per target)
  ens:    (rng 7 for the deck, as evaluate.task) error of the mean prediction over the group's seeds (mean of test_e over seeds; for pT, a relative error, this approximates the error of the
          mean prediction to second order), s68, h95, W/T/L.  For the deck, ens = evaluate.deck_step5 (the real 10-seed mean prediction)
  best:   best-holdout seed per target (evaluate.model), s68, h95, W/T/L; rng(7) as evaluate.task, so --orig reproduces results.json exactly
  plain:  s68 / h95 of the plain fit (0|16x16|0.003, seed 1) and the bootstrap standard error of its s68 per cell (200 resamples, rng 11)
s68 = (P84.13 - P15.87)/2, h95 = (P97.5 - P2.5)/2 of the error, report units (d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4).
--orig: only the original seed set (cfg 0: seed 1; cfg 1, 2, 3, 123 at 16x16: seeds 1-3; 12, 13, 23, 2w at 16x16: seeds 1-2; else seed 1), then self-check against results.json.
Default: every seed present for all five targets of a group.  cfg 0 always seed 1.  RI_PROCS = processes (default 16)."""
import argparse
import json
import os
import time
import warnings
import zlib
from multiprocessing import Pool

import numpy as np

import evaluate as EV

REF = "0|16x16|0.003"
CELLS = [(t, g, b) for t in EV.PAR for g in EV.REG for b in range(len(EV.BINS))]
_G = {}


def h95(e):
    e = e[np.isfinite(e)]
    return float(np.diff(np.percentile(e, [2.5, 97.5]))[0] / 2) if len(e) >= 20 else np.nan


def orig_seeds(cfg, h, lr):
    if cfg == "0":
        return {1}
    if h == "16x16" and lr == "0.003":
        if cfg in ("1", "2", "3", "123"):
            return {1, 2, 3}
        if cfg in ("12", "13", "23", "2w"):
            return {1, 2}
    return {1}


def tables(E, D, f):
    out = {f"{t}|{g}|{EV.BINS[b]}": f(E[t][EV.cell_mask(D[EV.SET[t]], g, b)]) for t, g, b in CELLS}
    return out | {f"{t}|{g}|all": f(E[t][EV.REG[g](D[EV.SET[t]]["eta"])]) for t in E for g in EV.REG}


def wtl(E, R, D, rng, order):
    """as evaluate.task. The rng stream depends on the target loop order, which in evaluate.py is the order in which the group's runs came out of glob
    (g['order']), so the same order is used here"""
    cnt, per, cells = {"W": 0, "T": 0, "L": 0}, {t: {"W": 0, "T": 0, "L": 0} for t in E}, {}
    for t, g, b in [c for t in order for c in CELLS if c[0] == t]:
        m = EV.cell_mask(D[EV.SET[t]], g, b)
        x = EV.boot(E[t][m], R[t][m], rng)
        v = EV.verdict(x) if np.isfinite(x[0]) else "T"
        cnt[v] += 1
        per[t][v] += 1
        cells[f"{t}|{g}|{EV.BINS[b]}"] = v
    return dict(all=cnt, per=per, cells=cells)


def task(a):
    name, kind, seed = a
    D, E = _G["D"], (_G["E"][name]["s"][seed] if kind == "s" else _G["E"][name][kind])
    # --orig copies evaluate.py's rng (7) and glob target order so its counts reproduce results.json; otherwise every bootstrap gets its own
    # crc32 rng and the fixed PAR order, so a rerun gives the same counts whatever order the runs come out of glob
    orig = _G["orig"]
    rng = np.random.default_rng(7 if orig and (kind == "best" or name == "deck5" and kind == "ens") else zlib.crc32(f"{name}|{kind}|{seed}".encode()))
    out = dict(s68=tables(E, D, EV.s68), h95=tables(E, D, h95))
    if name != REF:
        out["wtl"] = wtl(E, _G["E"][REF]["s"][1], D, rng, _G["E"][name]["order"] if orig else list(EV.PAR))
    return a, out


def plain_se(E, D):
    rng, se = np.random.default_rng(11), {}
    for t in E:
        for g in EV.REG:
            for b in list(range(len(EV.BINS))) + [None]:
                m = EV.REG[g](D[EV.SET[t]]["eta"]) if b is None else EV.cell_mask(D[EV.SET[t]], g, b)
                e = E[t][m]
                e = e[np.isfinite(e)]
                se[f"{t}|{g}|{'all' if b is None else EV.BINS[b]}"] = float(EV.s68w(e[rng.integers(0, len(e), (200, len(e)))]).std()) if len(e) >= 20 else np.nan
    return se


def load_groups(orig):
    groups, seq = {}, {}
    for r in EV.runs():
        groups.setdefault((r["cfg"], r["h"], r["lr"]), {}).setdefault(r["t"], []).append(r)
        seq.setdefault((r["cfg"], r["h"], r["lr"]), []).append((r["t"], int(r["s"])))  # glob order of the runs
    G = {}
    for (cfg, h, lr), rs in sorted(groups.items()):
        if set(rs) != set(EV.PAR):
            continue
        common = set.intersection(*[{int(r["s"]) for r in v} for v in rs.values()])
        if cfg == "0":
            common &= {1}
        elif orig:
            common &= orig_seeds(cfg, h, lr)
        if not common:
            continue
        S, loss, bestseed = {}, {}, {}
        for t, cand in rs.items():
            cand = [r for r in cand if int(r["s"]) in common]
            for r in cand:
                S.setdefault(int(r["s"]), {})[t] = np.load(r["path"] + ".npz")["test_e"].astype(np.float64)
                loss.setdefault(t, {})[int(r["s"])] = dict(hold=r["hold_loss"], train=r["train_loss"])
            bestseed[t] = int(min(cand, key=lambda r: r["hold_loss"])["s"])
        G[f"{cfg}|{h}|{lr}"] = dict(seeds=sorted(S), s=S, loss=loss, bestseed=bestseed, order=list(dict.fromkeys(t for t, s in seq[(cfg, h, lr)] if s in common)))
    return G


def add_deck(G):
    import learn_vars as LV
    single = LV._deck_errors()
    E, _ = EV.deck_step5()
    G["deck5"] = dict(seeds=list(range(1, len(single) + 1)), s={i + 1: d for i, d in enumerate(single)}, loss={}, bestseed=None, ens=E, order=list(EV.PAR))


def build(G, D):
    for g in G.values():
        g.setdefault("ens", {t: np.mean([g["s"][s][t] for s in g["seeds"]], 0) for t in EV.PAR})
        g["best"] = None if g["bestseed"] is None else {t: g["s"][g["bestseed"][t]][t] for t in EV.PAR}
    _G.update(E={n: dict(s=g["s"], ens=g["ens"], best=g["best"], order=g["order"]) for n, g in G.items()}, D=D)
    jobs = [(n, "s", s) for n, g in G.items() for s in g["seeds"]] + [(n, "ens", 0) for n in G] + [(n, "best", 0) for n, g in G.items() if g["best"]]
    with Pool(int(os.environ.get("RI_PROCS", 16))) as p:
        R = dict(p.imap_unordered(task, jobs, chunksize=1))
    res = {}
    for name, g in G.items():
        ps = {s: R[(name, "s", s)] for s in g["seeds"]}
        keys = list(ps[g["seeds"][0]]["s68"])
        a = np.array([[ps[s]["s68"][k] for k in keys] for s in g["seeds"]])
        o = dict(seeds=g["seeds"], hold_loss={t: d for t, d in ((t, {s: v["hold"] for s, v in d.items()}) for t, d in g["loss"].items())},
                 train_loss={t: {s: v["train"] for s, v in d.items()} for t, d in g["loss"].items()}, per_seed=ps, ens=R[(name, "ens", 0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # all-NaN cells (< 20 tracks)
            o["across"] = dict(s68_mean=dict(zip(keys, np.nanmean(a, 0))), s68_min=dict(zip(keys, np.nanmin(a, 0))), s68_max=dict(zip(keys, np.nanmax(a, 0))))
        if name != REF:
            w = np.array([ps[s]["wtl"]["all"]["W"] for s in g["seeds"]])
            o["across"] |= dict(better_mean=float(w.mean()), better_min=int(w.min()), better_max=int(w.max()), better_per_seed=w.tolist())
            for t in EV.PAR:
                w = np.array([ps[s]["wtl"]["per"][t]["W"] for s in g["seeds"]])
                o["across"][f"better_{t}"] = dict(mean=float(w.mean()), min=int(w.min()), max=int(w.max()))
        if g["best"]:
            o["best"] = dict(R[(name, "best", 0)], seed={t: s for t, s in g["bestseed"].items()})
        res[name] = o
    ref = G[REF]["s"][1]
    return res, dict(s68=res[REF]["per_seed"][1]["s68"], h95=res[REF]["per_seed"][1]["h95"], s68_boot_se=plain_se(ref, D))


def same(a, b):
    return a == b or (np.isnan(a) and np.isnan(b))


def check(res):
    old = json.load(open(EV.HERE / "results.json"))
    bad, n = [], 0
    for name, rows in old["rows"].items():
        if name not in res:
            bad.append(f"{name}: missing (not in my groups)")
            continue
        mine = res[name]["ens"] if name == "deck5" else res[name]["best"]
        n += 1
        d = [k for k, v in rows.items() if not same(float(mine["s68"][k]), float(v))]
        if len(rows) != len(mine["s68"]) or d:
            bad.append(f"{name}: s68 rows differ in {len(d)} cells {d[:3]}")
        if name in old["wtl"]:
            ow, w = old["wtl"][name], mine.get("wtl")
            if not (w and w["all"] == ow["all"] and w["per"] == ow["per"] and w["cells"] == ow["cells"]):
                bad.append(f"{name}: W/T/L differ, mine {w and w['all']} vs results.json {ow['all']}")
    print(f"CHECK vs results.json: {n} groups compared, {len(bad)} mismatches")
    for b in bad:
        print("  MISMATCH", b)
    assert not bad, "self-check failed"
    print("CHECK PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", action="store_true", help="original seed set only, then self-check against results.json")
    ap.add_argument("--out", default=str(EV.HERE / "results_seeds.json"))
    ap.add_argument("--nb", type=int, default=2000, help="bootstrap resamples for better/equal/worse (--orig always uses evaluate.NB = 400)")
    a = ap.parse_args()
    _G["orig"] = a.orig
    if not a.orig:
        EV.NB = a.nb  # fewer Monte Carlo flips of cells at the 95 % boundary than with 400
    t0 = time.time()
    D = {n: dict(np.load(EV.HERE / "data" / f"{n}.npz", allow_pickle=False)) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    G = load_groups(a.orig)
    add_deck(G)
    print(f"{len(G)} groups, {sum(len(g['seeds']) for g in G.values())} seed-runs, loaded in {time.time() - t0:.0f} s", flush=True)
    res, plain = build(G, D)
    print(f"evaluated in {time.time() - t0:.0f} s", flush=True)
    out = dict(ref=REF, orig=a.orig, bins=EV.BINS, regions=list(EV.REG), plain=plain, groups=res)
    open(a.out, "w").write(json.dumps(out, default=float))
    print("wrote", a.out, f"{time.time() - t0:.0f} s")
    if a.orig:
        check(res)


if __name__ == "__main__":
    main()
