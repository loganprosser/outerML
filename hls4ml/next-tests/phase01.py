"""Phases 0 and 1 of PLAN.md on the fpga-config data (truth hits, outer tracker): where the d0 / z0 error sits, how the two views
correlate, two floors from the true helix, and the best linear estimate from the hit offsets per (pT, |eta|, hit pattern) bin.
No training. Writes results/phase01.json and prints the tables.

Data layout (fpga-config/data.py, train.py): X[:, :5] FastFit c, eta, phi (canonical: innermost hit at phi = 0), d0, z0 [cm];
X[:, 5:35] per hit slot x, y, z, r [cm], mask; X[:, 35:59] per slot r [cm], xy offset, z offset [um] from FastFit's helix, mask;
X[:, 59:63] classic.py inner-hit fits [um, minus FastFit]. Truth: d0, z0 [cm], c_t, eta_t, phi_t (canonical). train_disp holds
32 copies of each track as 32 blocks (odd blocks z-mirrored); every copy keeps its scatter, so copy 0 carries all the
independent scattering (43.7k tracks): the linear fits use it alone.

Run from outerML:
  python hls4ml/next-tests/phase01.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FC = HERE.parent / "fpga-config"
(HERE / "results").mkdir(exist_ok=True)
SEEDS, LRS = (42, 1337, 2024), ("0.003", "0.001", "0.0003")
K_COPIES = 32
C_TO_R_INV = 0.003 * 3.811  # pipeline_full.PCA_C_TO_R_INV: R [cm] = 1 / (C_TO_R_INV |c|)
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
ETA_REG = (("barrel", 0, 0.9), ("overlap", 0.9, 1.6), ("endcap", 1.6, 9))
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
OUT = {}


def load(name):
    d = dict(np.load(FC / "data" / f"{name}.npz"))
    X = d["X"]
    L = X[:, 35:59].reshape(-1, 6, 4)
    return dict(d, ff=X[:, :5], raw=X[:, 5:35].reshape(-1, 6, 5), dxy=L[:, :, 1], dz=L[:, :, 2], m=L[:, :, 3] > 0.5,
                cl=X[:, 59:63], aeta=np.abs(X[:, 1]), pat=(L[:, 3:, 3] > 0.5) @ np.array([1, 2, 4]))


def first_copy(d):
    n = len(d["d0"]) // K_COPIES
    return {k: v[:n] for k, v in d.items()}


def runs_pred(size, t, s, tag):
    """3-seed mean fixed-point prediction [um] of fpga-config/runs/{size}/{t}_{s}, the lr with the best mean holdout NLL"""
    stem = lambda lr, sd: FC / "runs" / size / f"{t}_{s}_lr{lr}_seed{sd}"
    lr = min(LRS, key=lambda lr: np.mean([json.loads(Path(f"{stem(lr, sd)}.json").read_text())["best_hold_nll"] for sd in SEEDS]))
    return np.mean([np.load(f"{stem(lr, sd)}.npz")[f"{tag}_fixq_pred_um"] for sd in SEEDS], 0)


def score(e, cut):
    return dict(res=s68(e), tail=float(np.mean(np.abs(e) > cut)), n=int(len(e)))


def true_circle(d):
    """centre, radius, sign of the true helix in the canonical frame (hits-signal/data.py circle(), truth parameters)"""
    sign = np.where(d["c_t"] < 0, -1.0, 1.0)
    R = 1 / (C_TO_R_INV * np.abs(d["c_t"]))
    phig = np.where(sign < 0, d["phi_t"] - np.pi, d["phi_t"])
    u = np.stack([np.sin(phig), -np.cos(phig)], 1)
    return ((R - sign * d["d0"])[:, None] * u), R, sign, u


# ---------------------------------------------------------------- phase 0.3: floors from the true helix
def floors(d):
    """d0 error [um] of (a) the circle with the TRUE radius through the 2 innermost hits (no curvature error), and (b) the circle
    with the true radius and true phi through the innermost hit alone (all error = that hit's offset from the true helix:
    scattering in the material inside it). Also the true-helix residual of each hit (sanity: um scale)."""
    C, R, sign, u = true_circle(d)
    h = d["raw"][:, :, :2]
    res_true = np.linalg.norm(h - C[:, None, :], axis=2) - R[:, None]  # [N, 6] cm
    # (b) |h1 - t u| = R, t = R - sign d0: t = h1.u +- sqrt((h1.u)^2 - |h1|^2 + R^2), the root nearest R
    h1 = h[:, 0]
    hu = (h1 * u).sum(1)
    disc = np.sqrt(np.maximum(hu ** 2 - (h1 ** 2).sum(1) + R ** 2, 0))
    t = np.where(np.abs(hu + disc - R) < np.abs(hu - disc - R), hu + disc, hu - disc)
    d0_b = (R - t) / sign
    # (a) circle of radius R through h1, h2: two centres on the perpendicular bisector, take the one nearest the true centre
    h2 = h[:, 1]
    mid, ch = (h1 + h2) / 2, h2 - h1
    L = np.linalg.norm(ch, axis=1)
    nrm = np.stack([-ch[:, 1], ch[:, 0]], 1) / L[:, None]
    k = np.sqrt(np.maximum(R ** 2 - (L / 2) ** 2, 0))
    c1, c2 = mid + k[:, None] * nrm, mid - k[:, None] * nrm
    Ca = np.where((np.linalg.norm(c1 - C, axis=1) < np.linalg.norm(c2 - C, axis=1))[:, None], c1, c2)
    # signed d0 of a circle (centre Ca, radius R, the true sign): d0 = sign (R - |Ca|) when the centre is along u
    d0_a = sign * (R - np.linalg.norm(Ca, axis=1) * np.sign((Ca * u).sum(1)))
    return 1e4 * (d0_a - d["d0"]), 1e4 * (d0_b - d["d0"]), 1e4 * res_true


# ---------------------------------------------------------------- phase 1: best linear estimate per bin
def pt_ff(d, k):
    return k / np.abs(d["ff"][:, 0])


def design(d, view, extra):
    """per-track regressors: the 6 offsets of the view (0 where missing) and optionally the classic.py inner-hit fits. The xy
    offsets are multiplied by the charge sign: d0 is signed relative to the circle centre, which sits on the other side for the
    other charge, so the same offset moves d0 the opposite way (unsigned, a linear fit over both charges averages to ~0)."""
    F = [d["dxy"] * np.sign(d["ff"][:, :1]) if view == "xy" else d["dz"]]
    if extra:
        F.append(d["cl"][:, :2] if view == "xy" else d["cl"][:, 2:])
    return np.concatenate([np.ones((len(d["d0"]), 1))] + F, 1)


def bin_id(d, pt, pt_edges, eta_edges):
    return (np.digitize(pt, pt_edges) * 100 + np.digitize(d["aeta"], eta_edges)) * 10 + d["pat"]


def fit_bins(Xtr, ytr, btr, lam, min_n):
    """ridge per bin; bins with < min_n tracks fall back to the fit over their (pT, |eta|) cell, then to the global fit"""
    def ridge(X, y):
        A = X.T @ X
        A[1:, 1:] += lam * np.trace(A[1:, 1:]) / max(A.shape[0] - 1, 1) * np.eye(A.shape[0] - 1)
        return np.linalg.solve(A, X.T @ y)
    W = {"all": ridge(Xtr, ytr)}
    for cell in np.unique(btr // 10):
        m = btr // 10 == cell
        if m.sum() >= min_n:
            W[("cell", cell)] = ridge(Xtr[m], ytr[m])
    for b in np.unique(btr):
        m = btr == b
        if m.sum() >= min_n:
            W[("bin", b)] = ridge(Xtr[m], ytr[m])
    return W


def predict(W, X, b):
    out = np.empty(len(X))
    for i, bi in enumerate(b):
        w = W.get(("bin", bi)) if ("bin", bi) in W else W.get(("cell", bi // 10), W["all"])
        out[i] = X[i] @ w
    return out


def linear_optimal(tr, te, view, target_te, target_tr, k, extra, pt_edges, eta_edges, lam=1e-4, min_n=150):
    Xtr, Xte = design(tr, view, extra), design(te, view, extra)
    btr, bte = bin_id(tr, pt_ff(tr, k), pt_edges, eta_edges), bin_id(te, pt_ff(te, k), pt_edges, eta_edges)
    W = fit_bins(Xtr, target_tr, btr, lam, min_n)
    return predict(W, Xte, bte), predict(W, Xtr, btr)


def table(title, rows, cut):
    print(f"\n{title}  (1σ resolution [um], tails = |error| > {cut:.0f} um)")
    for name, e in rows:
        s = score(e, cut)
        print(f"  {name:<52s} {s['res']:8.1f}  tails {100 * s['tail']:5.1f}%")


def by_bins(name, T, errs, cut):
    """errors of several methods per true-pT bin, |eta| region and number of hits"""
    out = {}
    nh = T["m"].sum(1)
    cuts = [(f"pT {lo:g}-{hi:g}", (T["pt"] >= lo) & (T["pt"] < hi)) for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:])]
    cuts += [(reg, (T["aeta"] >= lo) & (T["aeta"] < hi)) for reg, lo, hi in ETA_REG]
    cuts += [(f"{n} hits", nh == n) for n in range(3, 7)]
    print(f"\n{name}: 1σ resolution [um] / tails [%] by population")
    print(f"  {'population':<14s} {'tracks':>7s} " + " ".join(f"{k:>18s}" for k in errs))
    for lab, m in cuts:
        if m.sum() < 30:
            continue
        sc = {k: score(e[m], cut) for k, e in errs.items()}
        out[lab] = sc
        print(f"  {lab:<14s} {int(m.sum()):7d} " + " ".join(f"{s['res']:9.1f} / {100 * s['tail']:5.1f}%" for s in sc.values()))
    return out


def main():
    tr_all, td, tp = load("train_disp"), load("test_disp"), load("test_prompt")
    tr = first_copy(tr_all)
    k = float(np.median(tr["pt"] * np.abs(tr["c_t"])))  # pT [GeV] = k / |c|
    pt_edges = np.quantile(pt_ff(tr, k), np.linspace(0, 1, 9)[1:-1])
    eta_edges = np.array([0.4, 0.9, 1.2, 1.6, 2.0])
    OUT["setup"] = dict(k=k, pt_edges=pt_edges.tolist(), eta_edges=eta_edges.tolist(), n_fit=len(tr["d0"]))

    # ---- d0 (displaced test) and z0 (prompt test): FastFit, inner-hit fits, nets, best linear
    e_ff_d0 = 1e4 * (td["ff"][:, 3] - td["d0"])
    cut_d0 = 3 * s68(e_ff_d0)
    y_tr_d0 = 1e4 * (tr["d0"] - tr["ff"][:, 3])
    d0_net_xy = runs_pred("16x16", "d0", "ff_xy", "disp")
    d0_net_cl = runs_pred("16x16", "d0", "ff_cl", "disp")
    lin = {}
    for extra in (False, True):
        p_te, p_tr = linear_optimal(tr, td, "xy", None, y_tr_d0, k, extra, pt_edges, eta_edges)
        lin[extra] = (1e4 * td["ff"][:, 3] + p_te - 1e4 * td["d0"], 1e4 * tr["ff"][:, 3] + p_tr - 1e4 * tr["d0"])
    d0_rows = [("FastFit", e_ff_d0), ("2 innermost hits, FastFit radius (classic.py)", td["cl"][:, 0] + e_ff_d0),
               ("16x16 net, FastFit + xy offsets", d0_net_xy - 1e4 * td["d0"]),
               ("16x16 net, FastFit + inner-hit fits (the pick)", d0_net_cl - 1e4 * td["d0"]),
               ("best linear per bin, xy offsets", lin[False][0]), ("best linear per bin, xy offsets + inner fits", lin[True][0]),
               ("  (same, on its own training tracks)", lin[True][1])]
    table("PHASE 1, d0, displaced test", d0_rows, cut_d0)
    OUT["d0"] = {n: score(e, cut_d0) for n, e in d0_rows}
    b = td["aeta"] < 0.9
    OUT["d0_barrel"] = {n: score(e[b], cut_d0) for n, e in d0_rows[:-1]}
    print("  barrel: " + ", ".join(f"{n.split(',')[0]} {v['res']:.1f}" for n, v in OUT["d0_barrel"].items()))

    tz = first_copy(tr_all)  # copy 0 is not mirrored
    e_ff_z0 = 1e4 * (tp["ff"][:, 4] - tp["z0"])
    cut_z0 = 3 * s68(e_ff_z0)
    y_tr_z0 = 1e4 * (tz["z0"] - tz["ff"][:, 4])
    z0_net_cl = 1e4 * tp["ff"][:, 4] + runs_pred("16x16", "z0", "ff_cl", "prompt")
    z0_net_z = 1e4 * tp["ff"][:, 4] + runs_pred("16x16", "z0", "ff_z", "prompt")
    linz = {}
    for extra in (False, True):
        p_te, p_tr = linear_optimal(tz, tp, "z", None, y_tr_z0, k, extra, pt_edges, eta_edges)
        linz[extra] = (1e4 * tp["ff"][:, 4] + p_te - 1e4 * tp["z0"], 1e4 * tz["ff"][:, 4] + p_tr - 1e4 * tz["z0"])
    z0_rows = [("FastFit", e_ff_z0), ("2 innermost hits line (classic.py)", tp["cl"][:, 2] + e_ff_z0),
               ("16x16 net, FastFit + z offsets", z0_net_z - 1e4 * tp["z0"]),
               ("16x16 net, FastFit + inner-hit fits (the pick)", z0_net_cl - 1e4 * tp["z0"]),
               ("best linear per bin, z offsets", linz[False][0]), ("best linear per bin, z offsets + inner fits", linz[True][0]),
               ("  (same, on its own training tracks)", linz[True][1])]
    table("PHASE 1, z0, prompt test", z0_rows, cut_z0)
    OUT["z0"] = {n: score(e, cut_z0) for n, e in z0_rows}

    # ---- phase 0.1: error budget by population
    OUT["budget_d0"] = by_bins("PHASE 0.1, d0 (displaced test)", td, {"FastFit": e_ff_d0, "2-hit circle": td["cl"][:, 0] + e_ff_d0,
                                                                      "net (pick)": d0_net_cl - 1e4 * td["d0"],
                                                                      "best linear": lin[True][0]}, cut_d0)
    OUT["budget_z0"] = by_bins("PHASE 0.1, z0 (prompt test)", tp, {"FastFit": e_ff_z0, "2-hit line": tp["cl"][:, 2] + e_ff_z0,
                                                                   "net (pick)": z0_net_cl - 1e4 * tp["z0"],
                                                                   "best linear": linz[True][0]}, cut_z0)

    # ---- phase 0.2: correlation of the d0 and z0 errors, same tracks (prompt test), by |eta| region
    e_d0p = runs_pred("16x16", "d0", "ff_cl", "prompt") - 1e4 * tp["d0"]
    e_ffd0p = 1e4 * (tp["ff"][:, 3] - tp["d0"])
    OUT["corr"] = {}
    print("\nPHASE 0.2, correlation of d0 and z0 errors per track (prompt test)")
    for reg, lo, hi in (("all", 0, 9),) + ETA_REG:
        m = (tp["aeta"] >= lo) & (tp["aeta"] < hi)
        rob = lambda a, b: float(np.corrcoef(np.clip(a, *np.percentile(a, [1, 99])), np.clip(b, *np.percentile(b, [1, 99])))[0, 1])
        OUT["corr"][reg] = dict(fastfit=rob(e_ffd0p[m], e_ff_z0[m]), nets=rob(e_d0p[m], (z0_net_cl - 1e4 * tp["z0"])[m]))
        print(f"  {reg:<8s} FastFit {OUT['corr'][reg]['fastfit']:+.3f}   nets {OUT['corr'][reg]['nets']:+.3f}   ({int(m.sum())} tracks)")

    # ---- phase 0.3: floors from the true helix (prompt test: real tracks)
    ea, eb, res_true = floors(tp)
    print("\nPHASE 0.3, d0 floors on real prompt tracks (true helix)")
    print("  true-helix residual per slot, 1σ [um]: " + ", ".join(f"{s68(res_true[tp['m'][:, j], j]):.1f}" for j in range(6)))
    rows = [("FastFit", e_ffd0p), ("2 innermost hits, FastFit radius", tp["cl"][:, 0] + e_ffd0p),
            ("2 innermost hits, TRUE radius", ea), ("innermost hit alone, true radius and phi", eb),
            ("net (pick), prompt test", e_d0p)]
    table("  d0 on real prompt tracks", rows, cut_d0)
    OUT["floors"] = {n: score(e, cut_d0) for n, e in rows}
    OUT["floors_barrel"] = {n: score(e[tp["aeta"] < 0.9], cut_d0) for n, e in rows}
    print("  barrel: " + ", ".join(f"{n} {v['res']:.1f}" for n, v in OUT["floors_barrel"].items()))
    (HERE / "results" / "phase01.json").write_text(json.dumps(OUT, indent=1, default=float))


if __name__ == "__main__":
    main()
