"""tails sanity check: s68 vs h95 = (P97.5-P2.5)/2 vs out3 = fraction |e| > 3 x plain-fit s68 (same cell), paired bootstrap vs plain fit.
All five seeds of every 16x16 configuration (2026-12-01; first run used the original seeds only). Run: bash run.sh tails.py  -> tails.json"""
import json, os
from multiprocessing import Pool
import numpy as np
import evaluate as EV
import learn_vars as LV

SEEDS = {c: (1, 2, 3, 4, 5) for c in ("1", "2", "3", "123", "12", "13", "23", "2w")}
PAR, B = EV.PAR, EV.NB
CELLS = ["all"] + EV.BINS  # all |eta|; true-pT groups


def rd(cfg, t, s):
    n = f"{EV.HERE}/runs/{cfg}_{t}_16x16_lr0.003_s{s}"
    return np.load(n + ".npz")["test_e"].astype(np.float64), __import__("json").load(open(n + ".json"))["hold_loss"]


def models(t):
    M = {"plain": rd("0", t, 1)[0]}
    for cfg, ss in SEEDS.items():
        r = {s: rd(cfg, t, s) for s in ss}
        for s, (e, _) in r.items():
            M[f"{cfg}_s{s}"] = e
        M[f"{cfg}_best"] = r[min(r, key=lambda s: r[s][1])][0]
    return M


def stats(x):  # x [..., n] -> s68, h95
    p = np.percentile(x, [2.5, 15.87, 84.13, 97.5], axis=-1)
    return (p[2] - p[1]) / 2, (p[3] - p[0]) / 2


def task(a):
    t, c = a
    M, D = _M[t], _D[t]
    m = np.ones(len(D["pt"]), bool) if c == "all" else (D["pt"] >= EV.PT[CELLS.index(c) - 1]) & (D["pt"] < EV.PT[CELLS.index(c)])
    m &= _OK[t]
    rng = np.random.default_rng(11)
    n = int(m.sum())
    ix = rng.integers(0, n, (B, n))
    P = M["plain"][m]
    thr = 3 * EV.s68(P)
    ps, ph = stats(P[ix])
    po = (np.abs(P[ix]) > thr).mean(-1)
    out = {}
    for k, e in M.items():
        x = e[m]
        s, h = stats(x)
        o = float((np.abs(x) > thr).mean())
        if k == "plain":
            out[k] = dict(s68=s, h95=h, out3=o, n=n, thr=thr)
            continue
        xs, xh = stats(x[ix])
        xo = (np.abs(x[ix]) > thr).mean(-1)
        ci = lambda d: [float(v) for v in np.percentile(d, [2.5, 97.5])]
        out[k] = dict(s68=s, h95=h, out3=o, ds68=s - EV.s68(P), ds68_ci=ci(xs - ps), dh95=h - ph_full(P), dh95_ci=ci(xh - ph),
                      dout3=o - float((np.abs(P) > thr).mean()), dout3_ci=ci(xo - po))
    return t, c, out


def ph_full(P):
    return stats(P)[1]


def main():
    global _M, _D, _OK
    D = {n: np.load(f"{EV.HERE}/data/{n}.npz") for n in ("test_prompt", "test_disp")}
    _D = {t: dict(pt=D[EV.SET[t]]["pt"]) for t in PAR}
    _M = {t: models(t) for t in PAR}
    dk = LV._deck_errors()  # 10 seeds
    deck, _ = EV.deck_step5()
    for t in PAR:
        _M[t]["deck_mean10"] = deck[t].astype(np.float64)
        for i, d in enumerate(dk):
            _M[t][f"deck_s{i}"] = d[t].astype(np.float64)
    _OK = {t: np.all([np.isfinite(e) for e in _M[t].values()], 0) for t in PAR}
    print({t: int((~_OK[t]).sum()) for t in PAR}, "non-finite tracks dropped", flush=True)
    with Pool(16) as p:
        res = p.map(task, [(t, c) for t in PAR for c in CELLS])
    R = {}
    for t, c, o in res:
        R.setdefault(t, {})[c] = o
    json.dump(R, open(f"{EV.HERE}/tails.json", "w"), default=float)


if __name__ == "__main__":
    main()
