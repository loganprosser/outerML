"""nnbox evaluation on the common muons of the manual-gigafitter harness (evaluate_stubs.py imported unchanged; rows added through prepare's extra hook, as boxcheap eval_bc.py).
usage: eval_nb.py TEST [B=400] [bseeds=7,8]   TEST = g17 | pu  -> results_nnbox_{TEST}.json
Rows added (beam: z0 phi pt eta; free: d0):
  B1, B1 + LUT (LUT = ES.my_lut fitted on the non-holdout training muons of the B1 files: nb_prompt_train / nb_wide_train), improved KF + LUT (nnbox muons) (same LUT procedure, K4c),
  K4c + net {set} {size} s{seed}  (control; nets runs_ctrl_*), B1 + net {set} {size} s{seed} (test; runs_b1_*): learning rate per (arm, size, set, parameter) = lowest mean holdout NLL over the 3 seeds;
  ... mean3 (mean of the 3 seeds' predictions, secondary), ... best9 (kf-nn protocol: the single lowest-holdout-NLL net of 3 lr x 3 seeds, secondary).
The harness rows (improved KF + LUT, Frankenstein c 16x16 = kf-nn's original net, official KF, ...) stay."""
import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import evaluate_stubs as ES
import evaluate as KE

HERE = Path(__file__).resolve().parent
HR = ES.HR
SEEDS = (42, 1337, 2024)
KN = KE.HERE
IMPL = ES.IMPL


def D_of(p):
    return {k: v for k, v in np.load(p).items()}


def choose(rdir, t, s):
    """-> (lr by mean holdout NLL over seeds, {lr: mean NLL}, best9 (lr, seed))"""
    nll = {}
    for f in glob.glob(f"{rdir}/{t}_{s}_lr*_seed*.json"):
        m = json.load(open(f))
        nll.setdefault(m["lr"], {})[m["seed"]] = m["best_hold_nll"]
    mean = {lr: float(np.mean(list(v.values()))) for lr, v in nll.items() if len(v) == len(SEEDS)}
    if not mean:
        return None
    best9 = min(((lr, sd) for lr, v in nll.items() for sd in v), key=lambda a: nll[a[0]][a[1]])
    return min(mean, key=mean.get), mean, best9


def net_rows(Dx, rdir, sizes, sets, pars, test, arm):
    """-> {row name: P [len(Dx), 5]}, info"""
    rows, info = {}, {}
    for sz in sizes:
        for s in sets:
            ch = {t: choose(f"{rdir}/{sz}", t, s) for t in pars}
            if any(v is None for v in ch.values()):
                continue
            tag = f"{arm} + net {s.split('_')[0] if s == 'c_cov_res' else s} {sz}"
            info[tag] = {t: dict(lr=ch[t][0], mean_hold_nll=ch[t][1], best9=ch[t][2]) for t in pars}
            P = {f"s{sd}": Dx["B"][:, 1].copy() for sd in SEEDS}
            P["mean3"], P["best9"] = Dx["B"][:, 1].copy(), Dx["B"][:, 1].copy()
            for t in pars:
                col = {"d0": 3, "z0": 4, "phi": 2, "pt": 0, "eta": 1}[t]
                lr = ch[t][0]
                pr = {sd: np.load(f"{rdir}/{sz}/{t}_{s}_lr{lr:g}_seed{sd}.npz")[f"{test}_fixed_pred"].astype(np.float64) for sd in SEEDS}
                for sd in SEEDS:
                    P[f"s{sd}"][:, col] = KE.net_params(Dx, 1, pr[sd], t)[:, col]
                P["mean3"][:, col] = KE.net_params(Dx, 1, np.mean([pr[sd] for sd in SEEDS], 0), t)[:, col]
                lb, sb = ch[t][2]
                P["best9"][:, col] = KE.net_params(Dx, 1, np.load(f"{rdir}/{sz}/{t}_{s}_lr{lb:g}_seed{sb}.npz")[f"{test}_fixed_pred"].astype(np.float64), t)[:, col]
            for k, v in P.items():
                rows[f"{tag} {k}"] = v
    return rows, info


def main():
    test = sys.argv[1]
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    bseeds = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "7,8").split(",")]
    res = dict(test=test, B=nb, bseeds=bseeds)
    for mode, c in (("beam", 0), ("free", 1)):
        info = {}

        def add(E, idx, pars, D):
            NB = D_of(HERE / f"nb_{test}_c{c}.npz")
            ib, dup = ES.lookup(D, NB["pt"], NB["eta"], NB["phi"], NB["evt"])
            info["b1_missing"], info["b1_dup"] = int((ib < 0).sum()), dup
            tk = lambda P: np.stack([ES.take(P[:, j], ib) for j in range(5)], 1)
            trn = "prompt" if mode == "beam" else "wide"
            Tb, Tk = D_of(HERE / f"nb_{trn}_train.npz"), D_of(HERE / f"nk_{trn}_train.npz")
            info["lut_train_b1"], info["lut_train_k4c"] = len(Tb["pt"]), len(Tk["pt"])
            Pb1 = tk(NB["B"][:, 1])
            E["B1"] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in HR.errs(D, Pb1).items()}
            E["B1 + LUT"] = ES.my_lut(Tb, Tb["B"][:, 1], D, Pb1, pars)
            E["improved KF + LUT (nnbox muons)"] = ES.my_lut(Tk, Tk["B"][:, 1], D, D["B"][:, 1], pars)
            sub = "beam" if mode == "beam" else "d0"
            NK = D_of(HERE / f"nk_{test}_c{c}.npz")  # control nets' test rows = kf-nn's nn_{test}_c{c}.npz rows (same build); asserted
            assert np.array_equal(NK["evt"], D["evt"]) and np.array_equal(NK["pt"], D["pt"]) and np.allclose(NK["B"], D["B"], equal_nan=True)
            rk, ik = net_rows(D, HERE / f"runs_ctrl_{sub}", ("8x8", "16x16"), ("c_cov_res",), pars, test, "K4c")
            rb, ibf = net_rows(NB, HERE / f"runs_b1_{sub}", ("8x8", "16x16", "64x64"), ("c_cov_res", "c_ep"), pars, test, "B1")
            info["nets"] = {**ik, **ibf}
            for nm, P in rk.items():
                E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in HR.errs(D, P).items()}
            for nm, P in rb.items():
                E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in HR.errs(D, tk(P)).items()}

        ctx = ES.prepare(test, mode, extra=add)
        E = ctx["E"]
        sig = ES.sigma_tables(ctx)
        S = lambda sz, sd, arm, s="c": f"{arm} + net {s} {sz} {sd}"
        pairs = []  # (row, ref, tag)
        for sz in ("16x16", "8x8"):
            for sd in [f"s{x}" for x in SEEDS] + ["mean3", "best9"]:
                pairs += [(S(sz, sd, "B1"), "B1 + LUT", "a"), (S(sz, sd, "K4c"), IMPL, "b"), (S(sz, sd, "B1"), S(sz, sd, "K4c"), "c"),
                          (S(sz, sd, "K4c"), "improved KF + LUT (nnbox muons)", "b'")]
        for sd in [f"s{x}" for x in SEEDS] + ["mean3", "best9"]:
            pairs += [(S("64x64", sd, "B1"), "B1 + LUT", "a64"), (S("16x16", sd, "B1", "c_ep"), "B1 + LUT", "a_ep"), (S("64x64", sd, "B1"), S("16x16", sd, "K4c"), "c64")]
        pairs += [("B1 + LUT", IMPL, "base"), ("B1 + LUT", "improved KF + LUT (nnbox muons)", "base'"), ("Frankenstein c 16x16", IMPL, "kfnn"), ("improved KF + LUT (nnbox muons)", IMPL, "lut")]
        pairs = [p for p in pairs if p[0] in E and p[1] in E]
        ES._G["ctx"] = ctx
        out = {}
        for bs in bseeds:
            ES.SEED = bs
            with Pool(int(os.environ.get("RI_PROCS", 14))) as p:
                got = p.map(ES.wtl_task, [(r, f, nb) for r, f, _ in pairs], chunksize=1)
            for (r, f), cnt, cells in got:
                out[f"{r} vs {f} | b{bs}"] = dict(count=cnt, cells=cells)
        keep = [n for n in E if n.startswith(("B1", "K4c", "improved KF", "Frankenstein", "official KF"))]
        res[mode] = dict(notes=ctx["notes"], info=info, sigma={k: v for k, v in sig.items() if k in keep or k == "_n_cell"}, wtl=out, wtl_param=ES.per_param(out, ctx["pars"]),
                         pairs=[list(p) for p in pairs])
        print(mode, ctx["notes"], info.get("b1_missing"), flush=True)
        for r, f, tg in pairs:
            if tg in ("a", "b", "c", "kfnn", "base"):
                print(f"  [{tg}] {r} vs {f}: " + "  ".join("{W}/{T}/{L}".format(**out[f'{r} vs {f} | b{bs}']['count']) for bs in bseeds), flush=True)
    (HERE / f"results_nnbox_{test}.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
