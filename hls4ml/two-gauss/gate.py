"""Can the trigger tell, before trusting an estimate, how good it will be? For FastFit and the chosen FPGA nets (fixed point,
3-seed mean; d0 16x16 on displaced, z0 8x8 on prompt test tracks):
  1. lookup table: the per-track two-Gaussian function of FastFit pT and |eta| (kernel.py) refitted to each estimator's errors.
     Its 68% / 95% intervals vs the net's own sigma (±1σ, ±2σ), overall and per pT group, and the log-likelihood of both.
  2. garbage gate: 'garbage' = error beyond 3 of the table's 68% half-widths. Can a classifier flag it from pT and |eta| alone, or
     with the FastFit hit residuals (per hit: distance to the circle, z residual to the line)? 5-fold cross-validated boosted trees.
Writes plots/gate_roc.png and tables/gate.json. FC_DATA / FC_RUNS (as in fpga-config/train.py) select other datasets and runs,
e.g. the reco-hit ones (FC_DATA=data_reco FC_RUNS=runs_reco): outputs then get the suffix _reco.

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/two-gauss/gate.py
"""
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import fit as F
import kernel as K

mp, plt, HERE = F.mp, F.plt, F.HERE
OUT = {}
FLAG = 0.10  # fraction of tracks the gate may flag
DATA, RUNS = (mp.FC / os.environ.get(k, v) for k, v in (("FC_DATA", "data"), ("FC_RUNS", "runs")))
SUFFIX = "" if DATA.name == "data" else DATA.name.removeprefix("data")
NET_SET = os.environ.get("GATE_SET", "ff_cl")  # input set of the FPGA nets; on reco hits ff_local_cl is best


def half_width(sn, sw, w, q):
    """per track: half-width h of the central interval holding fraction q of the two-Gaussian mixture (bisection)"""
    lo, hi = np.zeros_like(sn), 10 * sw
    for _ in range(60):
        h = (lo + hi) / 2
        inside = (1 - w) * (2 * ndtr(h / sn) - 1) + w * (2 * ndtr(h / sw) - 1) < q
        lo, hi = np.where(inside, h, lo), np.where(inside, hi, h)
    return (lo + hi) / 2


def hit_features(X):
    """hit-fit quality from the 'local' block (6 slots x r, circle residual um, z residual um, mask)"""
    L = X[:, 35:59].reshape(-1, 6, 4)
    m = L[:, :, 3] > 0.5
    dc, dz = np.where(m, L[:, :, 1], 0), np.where(m, L[:, :, 2], 0)
    n = m.sum(1)
    rms = lambda d: np.sqrt((d ** 2).sum(1) / n)
    return np.column_stack([n, rms(dc), np.abs(dc).max(1), rms(dz), np.abs(dz).max(1), L[:, :, 1:3].reshape(len(X), -1), L[:, :, 0]])


def test(tag):
    """a test sample of the FPGA-net datasets (fpga-config/data.py, truth.py, classic.py) in um, as make_plots.fc_test"""
    d = np.load(DATA / f"test_{tag}.npz")
    return dict(d0=1e4 * d["d0"], z0=1e4 * d["z0"], ff_d0=1e4 * d["X"][:, 3], ff_z0=1e4 * d["X"][:, 4], eta=d["eta"], pt=d["pt"], X=d["X"], c_t=d["c_t"])


def gate(feats, y):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    p = cross_val_predict(clf, feats, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    cut = np.quantile(p, 1 - FLAG)
    return p, dict(auc=float(roc_auc_score(y, p)), caught=float(np.mean(p[y] >= cut)), purity=float(np.mean(y[p >= cut])))


def main():
    plt.rcParams.update({"font.size": 11})
    Td, Tp = test("disp"), test("prompt")
    assert np.array_equal(Td["eta"], Tp["eta"])  # same tracks, same order
    pt, eta = Tp["pt"] * np.abs(Tp["c_t"] / Tp["X"][:, 0]), np.abs(Tp["X"][:, 1])  # FastFit pT and |eta|
    net = lambda size, t, tag: [np.mean([r[1][f"{tag}_fixq_{q}_um"] for r in mp.runs(lambda lr, sd: RUNS / size / f"{t}_{NET_SET}_lr{lr}_seed{sd}")], 0)
                                for q in ("pred", "sigma")]
    (pd0, sd0), (pz0, sz0) = net("16x16", "d0", "disp"), net("8x8", "z0", "prompt")
    BASE = os.environ.get("GATE_BASE", "FastFit")  # the fit in X[:, :5]
    E = dict(d0_ff=dict(t="d0", who=BASE, err=Td["ff_d0"] - Td["d0"], lim=600, H=Td["X"]),
             d0_fpga=dict(t="d0", who="16×16 net", err=pd0 - Td["d0"], lim=600, H=Td["X"], sigma=sd0),
             z0_ff=dict(t="z0", who=BASE, err=Tp["ff_z0"] - Tp["z0"], lim=1500, H=Tp["X"]),
             z0_fpga=dict(t="z0", who="8×8 net", err=Tp["ff_z0"] + pz0 - Tp["z0"], lim=1500, H=Tp["X"], sigma=sz0))
    groups = [(pt >= lo) & (pt < hi) for lo, hi in zip(mp.PT_EDGES[:-1], mp.PT_EDGES[1:])] + [eta < F.BARREL, eta >= F.BARREL]  # then barrel, endcap
    fig, ax = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    for a, (key, s) in zip(ax, E.items()):
        e = s["err"]
        L = max(s["lim"], 10 * F.s68(e))  # the truth-hit window, widened where an estimator's errors are much larger (reco z0)
        k = np.abs(e) < L
        p, f = K.fit_function(e[k], pt[k], eta[k], L)
        mu, sn, sw, w = K.widths(p, pt, eta)
        h68, h95 = half_width(sn, sw, w, 0.6827), half_width(sn, sw, w, 0.9545)
        cover = lambda m: dict(n=int(m.sum()), in68=float(np.mean(np.abs(e[m] - mu) < h68[m])), in95=float(np.mean(np.abs(e[m] - mu) < h95[m])))
        o = OUT[key] = dict(window_um=L, params=list(map(float, p)), nll_function=f / k.sum(), table=[cover(np.ones(len(e), bool))] + [cover(g) for g in groups])
        if "sigma" in s:
            sg = np.minimum(s["sigma"], 100 * L)
            ncov = lambda m: dict(in68=float(np.mean(np.abs(e[m]) < sg[m])), in95=float(np.mean(np.abs(e[m]) < 2 * sg[m])))
            o["net_sigma"] = [ncov(np.ones(len(e), bool))] + [ncov(g) for g in groups]
            g_ = lambda q: K.nll(q[0], np.exp(q[1]) * sg[k], np.sqrt(np.exp(2 * q[1]) + np.exp(2 * q[2])) * sg[k],
                                 expit(q[3] + q[4] * np.log(sg[k] / np.median(sg[k]))), e[k], L)
            o["nll_net_sigma_mixture"] = minimize(g_, [0, np.log(0.8), np.log(1.5), -2, 0], method="Nelder-Mead", options=dict(maxiter=8000, fatol=1e-6)).fun / k.sum()
        # garbage gate; tracks outside the window count as garbage
        y = np.abs(e - mu) > 3 * h68
        base = np.column_stack([np.log(pt), eta])
        o["garbage_rate"] = float(y.mean())
        o["gate"] = {}
        for name, X_, ls in (("pT, |η|", base, ":"), ("+ hit residuals", np.column_stack([base, hit_features(s["H"])]), "-")):
            sc, o["gate"][name] = gate(X_, y)
            fpr, tpr, _ = roc_curve(y, sc)
            a.plot(fpr, tpr, ls, lw=1.8, color="#0072B2" if ls == "-" else "0.45", label=f"{name}: AUC {o['gate'][name]['auc']:.2f}")
        a.plot([0, 1], [0, 1], color="0.8", lw=0.8)
        a.axvline(FLAG, color="0.6", ls="--", lw=0.8)
        a.set(xlabel="fraction of good tracks flagged", xlim=(0, 1), ylim=(0, 1))
        a.set_title(f"${s['t'][0]}_0$, {s['who']}: {100 * y.mean():.1f}% garbage", fontsize=11.5)
        a.legend(frameon=False, fontsize=9.5, loc="lower right")
        mp.style(a, "both")
        print(key, json.dumps({q: v for q, v in o.items() if q != "params"}, default=lambda v: round(float(v), 4)), "\n", flush=True)
    ax[0].set_ylabel("fraction of garbage tracks flagged")
    fig.savefig(HERE / "plots" / f"gate_roc{SUFFIX}.png", dpi=180)
    plt.close(fig)
    (HERE / "tables" / f"gate{SUFFIX}.json").write_text(json.dumps(OUT, indent=1, default=float))


def check():
    """half_width reproduces a single Gaussian (w = 0) and the 68% width of a known mixture"""
    one = half_width(np.array([10.0]), np.array([30.0]), np.array([0.0]), 0.6827)[0]
    mix = half_width(np.array([10.0]), np.array([40.0]), np.array([0.2]), 0.6827)[0]
    assert abs(one - 10) < 0.01 and abs(0.8 * (2 * ndtr(mix / 10) - 1) + 0.2 * (2 * ndtr(mix / 40) - 1) - 0.6827) < 1e-6, (one, mix)


if __name__ == "__main__":
    check()
    main()
