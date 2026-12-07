"""read-only, run on the cluster through manual-gigafitter/run.sh (stdin): per pT group (all |eta|), 1 sigma of
  plain fit, its bootstrap standard error;
  deck Step 5: each of its 10 single seeds and their 10-seed mean prediction (what the deck and this study report);
  this study, 16x16, NN2 / NN3 / all three: each seed and the seed-mean prediction.
Prints JSON."""
import json

import numpy as np

import evaluate as EV

D = {n: dict(np.load(EV.HERE / "data" / f"{n}.npz", allow_pickle=False)) for n in ("test_prompt", "test_disp")}
D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
NB = len(EV.BINS)
s68 = EV.s68


def per_bin(t, e):
    return [s68(e[EV.cell_mask(D[EV.SET[t]], "all", b)]) for b in range(NB)]


# deck Step 5 single seeds: evaluate.deck_step5 with pred_all[k] in place of pred_all.mean(0)
WN = np.load(EV.RF / "w_nets_opt.npz")
orig = {k: WN[k] for k in WN.files}
deck = {}
for k in list(range(10)) + ["mean"]:
    class Fake(dict):
        files = list(orig)
    f = Fake({n: (v if not n.endswith("_pred_all") else (v if k == "mean" else v[k:k + 1])) for n, v in orig.items()})
    real = np.load
    np.load = lambda p, *a, **kw: f if str(p).endswith("w_nets_opt.npz") else real(p, *a, **kw)
    try:
        E, _ = EV.deck_step5()
    finally:
        np.load = real
    deck[k] = {t: per_bin(t, E[t]) for t in EV.PAR}

out = dict(bins=EV.BINS, deck_seeds={t: [deck[k][t] for k in range(10)] for t in EV.PAR}, deck_mean={t: deck["mean"][t] for t in EV.PAR})
rs = EV.runs()
for cfg in ("0", "2", "3", "123"):
    out[cfg] = {}
    for t in EV.PAR:
        cand = [r for r in rs if r["cfg"] == cfg and r["t"] == t and r["h"] == "16x16" and r["lr"] == "0.003"]
        es = [np.load(r["path"] + ".npz")["test_e"].astype(np.float64) for r in cand]
        out[cfg][t] = dict(seeds=[per_bin(t, e) for e in es], mean=per_bin(t, np.mean(es, 0)), hold=[r["hold_loss"] for r in cand])
        if cfg == "0":
            rng = np.random.default_rng(1)
            se = []
            for b in range(NB):
                x = es[0][EV.cell_mask(D[EV.SET[t]], "all", b)]
                x = x[np.isfinite(x)]
                se.append(float(np.std([s68(x[rng.integers(0, len(x), len(x))]) for _ in range(200)])))
            out[cfg][t]["boot_se"] = se
print(json.dumps(out, default=float))
