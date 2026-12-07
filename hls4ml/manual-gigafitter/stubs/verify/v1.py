"""verifier: independent recomputation of the gigafit rows, common set, LUT, sign conventions, W/T/L (reads only; writes verify/v1.json)"""
import json, sys
from pathlib import Path
import numpy as np
import evaluate_stubs as ES
HR = ES.HR
V = Path(__file__).resolve().parent
D_ = ES.DATA
K_FF = 0.003 * 3.811
out = {}
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
s68 = lambda e: float(np.diff(np.percentile(e[np.isfinite(e)], [15.87, 84.13]))[0] / 2)
PTE = [2, 5, 10, 30, 65, 100, 135, np.inf]
out["HR_PT"] = [float(x) for x in HR.PT]

def myerr(p, T):  # perigee (kappa, phi0, d, z0, tanl) -> report-unit errors with the dump truth
    return dict(d0=1e4 * (-p[:, 2] + T["d0h"]), z0=10 * (p[:, 3] - T["z0h"]), phi=1e3 * wrap(p[:, 1] - T["phi"]),
                pt=100 * (K_FF / np.abs(p[:, 0]) / T["pt"] - 1), eta=1e4 * (np.arcsinh(p[:, 4]) - T["eta"]))

for test in ("g17", "pu"):
    for mode, c in (("beam", 0), ("free", 1)):
        tag = f"{test}_{mode}"
        o = out[tag] = {}
        ctx = ES.prepare(test, mode)
        D, E, cm, idx = ctx["D"], ctx["E"], ctx["common"], ctx["idx"]
        T = {k: v for k, v in np.load(D_ / f"{test}_{c}.npz").items() if v.ndim}
        o["n_base"], o["n_common"], o["n_dump"] = len(cm), int(cm.sum()), len(T["pt"])
        # 1. truth agreement after matching
        for k, kk in (("pt", "pt"), ("eta", "eta"), ("phi", "phi"), ("d0h", "d0h"), ("z0h", "z0h"), ("evt", "evt")):
            if kk in D:
                o[f"truth_maxdiff_{k}"] = float(np.nanmax(np.abs(T[k][idx] - D[kk])))
        o["idx_unique"] = int(len(np.unique(idx))) == len(idx)
        # why muons drop from the common set
        pars = ctx["pars"]
        o["drop_by_row"] = {nm: int((~np.all([np.isfinite(e[p]) for p in pars], 0)).sum()) for nm, e in E.items()}
        if ctx["lim"] is not None:
            o["drop_by_limit"] = int((~np.all([np.isfinite(ctx["lim"][p]) for p in pars], 0)).sum())
        # 2. independent errors from the perigee (gfs.errors path with dump truth) vs E (HR.errs on params with kf-nn truth)
        for tg, nm in (("raw", ES.G_ROWS[0]), ("lor", ES.G_ROWS[1])):
            r = np.load(D_ / f"rows_{test}_{c}_{tg}.npz")
            me = myerr(r["p"][idx], {k: T[k][idx] for k in T})
            o[f"{tg}_maxdiff_vs_E"] = {p: float(np.nanmax(np.abs(me[p] - E[nm][p])[cm])) for p in pars}
            o[f"{tg}_maxdiff_rows_e_vs_E"] = {p: float(np.nanmax(np.abs(r["e"][idx][:, ["d0", "z0", "phi", "pt", "eta"].index(p)] - E[nm][p])[cm])) for p in pars}
            # opposite d0 sign / z mirror as alternative conventions
            if mode == "free":
                o[f"{tg}_d0_s68_correct_vs_flipped"] = [s68(me["d0"][cm]), s68((1e4 * (p_ := r["p"][idx])[:, 2] + 1e4 * T["d0h"][idx])[cm])]
        # 3. 1 sigma per bin all |eta| on the common set, my own s68 and bins, vs json
        R = json.load(open(ES.HERE / f"results_{test}.json"))[mode]["sigma"]
        bad = []
        for nm in list(E) + (["Cramer-Rao limit (L4m)"] if ctx["lim"] is not None else []):
            if nm == "Cramer-Rao limit (L4m)":
                continue
            for p in pars:
                for b in range(7):
                    m = cm & (D["pt"] >= PTE[b]) & (D["pt"] < PTE[b + 1])
                    v = s68(E[nm][p][m])
                    j = R[nm][f"{p}|all|{ES.BINS[b]}"]
                    if abs(v - j) > 1e-9 * max(1, abs(j)):
                        bad.append((nm, p, b, v, j))
        o["sigma_mismatch_vs_json"] = bad[:10]
        o["n_sigma_mismatch"] = len(bad)
        # 4. LUT: independent implementation
        trn = "tr_0" if mode == "beam" else "w_1"
        tr = {k: v for k, v in np.load(D_ / f"{trn}.npz").items() if v.ndim and k not in ("hr", "hl", "U", "lam", "radl", "mk")}
        rt = np.load(D_ / f"rows_{trn}_lor.npz")
        trm = ((tr["evt"] // 7) % 10 != 0)
        o["lut_train_n"], o["lut_hold_n"] = int(trm.sum()), int((~trm).sum())
        ptr = rt["p"][trm]
        etr = myerr(ptr, {k: tr[k][trm] for k in tr})
        ctr, eta_tr = -ptr[:, 0] / K_FF, np.arcsinh(ptr[:, 4])
        rl = np.load(D_ / f"rows_{test}_{c}_lor.npz")["p"][idx]
        cte, eta_te = -rl[:, 0] / K_FF, np.arcsinh(rl[:, 4])
        edges = np.quantile(np.abs(ctr), np.linspace(0, 1, 9)[1:-1])
        key = lambda cc, ee: (cc > 0) * 1000 + np.minimum(np.abs(ee) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.abs(cc))
        ktr, kte = key(ctr, eta_tr), key(cte, eta_te)
        me = myerr(rl, {k: T[k][idx] for k in T})
        lutd = {}
        for p in pars:
            med = {u: np.median(etr[p][ktr == u]) for u in np.unique(ktr)}
            m = np.array([med.get(u, 0.0) for u in kte])
            lutd[p] = 100 * ((1 + me[p] / 100) / (1 + m / 100) - 1) if p == "pt" else me[p] - m
            o[f"lut_maxdiff_{p}"] = float(np.nanmax(np.abs(lutd[p] - E[ES.G_ROWS[2]][p])[cm]))
        # train / test disjoint (keys)
        kt = set(map(tuple, np.round(np.stack([tr["pt"], tr["eta"], tr["phi"]], 1), 5)))
        o["test_keys_in_lut_train"] = int(sum(tuple(r) in kt for r in np.round(np.stack([T["pt"], T["eta"], T["phi"]], 1), 5)))
        # 5. hits sorted along the track; Lorentz shift size; raw vs lor
        h = T["hr"]; mk = T["mk"]
        rr = np.linalg.norm(h, axis=-1)
        dif = np.diff(rr, axis=1)[(mk[:, 1:] > 0)]
        o["hits_sorted_frac_nonincreasing_steps"] = float((dif < 0).mean())
        sh = np.linalg.norm(T["hl"] - T["hr"], axis=-1)[mk > 0]
        o["lorentz_shift_um_median_max"] = [float(1e4 * np.median(sh)), float(1e4 * sh.max())]
        o["nst_dist"] = {int(k): int(v) for k, v in zip(*np.unique(T["nst"], return_counts=True))}
        o["mean_nst_common"] = float(T["nst"][idx][cm].mean())
        # 6. W/T/L recompute (kf-holistic boot unchanged), rng seed 7 as builder and seed 11
        ES._G["ctx"] = ctx
        for seed in (7, 11):
            for row in (ES.G_ROWS if seed == 7 else ES.G_ROWS[2:]):
                for ref in (ES.OFF, ES.IMPL):
                    rng = np.random.default_rng(seed)
                    cnt = {"W": 0, "T": 0, "L": 0}
                    for g in ES.REG:
                        for p in pars:
                            for b in range(7):
                                m = cm & HR.cell_mask(D, g, b)
                                d = HR.boot(E[row][p][m], E[ref][p][m], rng)
                                cnt[HR.verdict(d) if np.isfinite(d[0]) else "T"] += 1
                    o[f"wtl_seed{seed}|{row} vs {ref}"] = "{W}/{T}/{L}".format(**cnt)
        print(tag, json.dumps(o)[:3000], flush=True)
json.dump(out, open(V / "v1.json", "w"), indent=1, default=float)
