"""bias study D, NN3 on the field-corrected fit -> fixed_nets.json, fixed_nets_tables.md.   Run: bash run.sh evaluate_fixed_nets.py   (CPU; RI_PROCS processes, default 24)
Inputs (per-track test outputs of the finished runs):
  bias/runs/{fix,fixrm}_0_{t}_16x16_lr0.003_s1   (no net: the fixed fit, gf_fixed.py FIXMODE=fix / fixrm)     bias/runs/{fix,fixrm}_3_{t}_16x16_lr0.003_s{1..5}  (NN3 on the fixed fit; test_nn3 = the net's correction)
  runs/0_{t}_16x16_lr0.003_s1  (plain fit)    runs/3_{t}_16x16_lr0.003_s{1..5}  (plain + NN3)
Rows per target (d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4; z0 on test_prompt, the others on test_disp, as evaluate.SET), all on the same tracks (all five parameters: 12,126 test tracks unless non-finite):
  plain, plain+NN3, fix, fix+NN3, fixrm, fixrm+NN3;  '+NN3' = base error + the net's correction, as one net (each of the 5 seeds) and as the 5-seed mean prediction (per-track mean of the 5 corrections).
1 sigma = (P84.13 - P15.87)/2 (evaluate.s68).  W/T/L: 100 cells (5 targets x 4 |eta| regions x 5 true-pT groups, evaluate.REG / PT), paired bootstrap (2000 resamples, one resample per cell shared by all rows) 95 % interval of
1 sigma(X) - 1 sigma(Y): W = X better (interval below 0), L = X worse (above 0), T otherwise (also cells with < 20 tracks).  Checks: cfg-0 runs vs fixed_fit.py (data/fix_{set}_reco.npz e_fix, e_fixrm)."""
import json
import os
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import evaluate as EV

HERE = Path(__file__).resolve().parent
M = HERE.parent
PAR = EV.PAR
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
NB = 2000
SEEDS = range(1, 6)
BASES = ("plain", "fix", "fixrm")
BLAB = dict(plain="plain fit", fix="fixed fit", fixrm="fixed fit + 1 hit removed")
NAME = lambda m, c, t, s: f"{m}_{c}_{t}_16x16_lr0.003_s{s}" if m else f"{c}_{t}_16x16_lr0.003_s{s}"
ROWS = [r for b in BASES for r in [b] + [f"{b}+nn{k}" for k in SEEDS] + [f"{b}+nnM"]]
_G = {}
REAL = os.environ.get("REAL") == "1"  # pT net rows realizable: pT' = pT_fit / (1 - c/100), error 100*((1+e/100)/(1-c/100)-1); else additive e + c (needs the true pT). -> fixed_nets_real.json / _tables_real.md
SUF = "_real" if REAL else ""


def path(b, c, t, s):
    return (HERE / "runs" if b != "plain" else M / "runs") / (NAME(None if b == "plain" else b, c, t, s))


def load_target(t):
    """-> dict row -> error array (12126), meta"""
    npz = lambda b, c, s: np.load(str(path(b, c, t, s)) + ".npz")
    E, meta = {}, {}
    for b in BASES:
        base = npz(b, 0, 1)["test_e"].astype(np.float64)
        E[b] = base
        nn = np.stack([npz(b, 3, k)["test_nn3"].astype(np.float64) for k in SEEDS])
        comb = (lambda c: 100 * ((1 + base / 100) / (1 - c / 100) - 1)) if (REAL and t == "pt") else (lambda c: base + c)
        for k in SEEDS:
            E[f"{b}+nn{k}"] = comb(nn[k - 1])
        E[f"{b}+nnM"] = comb(nn.mean(0))
        own = np.stack([npz(b, 3, k)["test_e"].astype(np.float64) for k in SEEDS])
        fin = np.isfinite(own) & np.isfinite(base)[None] & np.isfinite(nn)
        meta[f"{b}_runtest_e_minus_base_plus_nn_max_over_s68"] = float(np.abs(own - (base[None] + nn))[fin].max() / EV.s68(base))
    return E, meta


def task(a):
    t, g, b = a
    D, E = _G["D"][EV.SET[t]], _G["E"][t]
    m = _G["valid"][t] & (EV.cell_mask(D, g, b) if b is not None else np.ones(len(D["pt"]), bool))
    n = int(m.sum())
    if n < 20:
        return a, n, None, None  # ponytail: counted as 'U' (untestable), not as a tie
    rng = np.random.default_rng(zlib.crc32(f"{t}|{g}|{b}".encode()))
    ix = rng.integers(0, n, (NB, n))
    x = {r: E[r][m] for r in ROWS}
    return a, n, {r: EV.s68(x[r]) for r in ROWS}, {r: EV.s68w(x[r][ix]) for r in ROWS}


def verdict(bs, X, Y):
    d = bs[X] - bs[Y]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return "W" if hi < 0 else ("L" if lo > 0 else "T")


def pairs(X, kind):
    """list of (X row, Y row) pairs for 'one net' (per seed, or one pair for a net-free X) and the pair for the 5-seed mean"""
    base = X.split("+")[0]
    net = "+nn" in X
    if kind == "plain":
        Y = lambda k: "plain"
    elif kind == "plainnn":
        Y = lambda k: f"plain+nn{k}" if k != "M" else "plain+nnM"
    else:  # the fixed fit under the net
        Y = lambda k: base
    if not net:
        return [(X, Y(k)) for k in SEEDS] if kind == "plainnn" else [(X, Y(1))], (X, Y("M"))
    return [(f"{base}+nn{k}", Y(k)) for k in SEEDS], (f"{base}+nnM", Y("M"))


def fmt(x, nd=4):
    return f"{x:.{nd}g}"


def main():
    D = {n: dict(np.load(M / "data" / f"{n}.npz", allow_pickle=False)) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    E, meta, valid, nonfin = {}, {}, {}, {}
    for t in PAR:
        E[t], meta[t] = load_target(t)
        valid[t] = np.all([np.isfinite(E[t][r]) for r in ROWS], 0)
        nonfin[t] = int((~valid[t]).sum())
    # ---- check 1: cfg-0 runs vs fixed_fit.py per track
    parity = {}
    for t in PAR:
        j = PAR.index(t)
        fx = np.load(HERE / "data" / f"fix_{EV.SET[t]}_reco.npz")
        for b in ("fix", "fixrm"):
            a_, r_ = E[t][b], fx[f"e_{b}"][:, j]
            both = np.isfinite(a_) & np.isfinite(r_)
            parity[f"{t}|{b}"] = dict(n=len(a_), n_finite_both=int(both.sum()), n_finite_run_only=int((np.isfinite(a_) & ~np.isfinite(r_)).sum()), n_finite_fixed_fit_only=int((~np.isfinite(a_) & np.isfinite(r_)).sum()),
                                      max_abs_diff=float(np.abs(a_[both] - r_[both]).max()), max_abs_diff_over_s68=float(np.abs(a_[both] - r_[both]).max() / EV.s68(r_)), s68_run=EV.s68(a_), s68_fixed_fit=EV.s68(r_))
        pl = np.load(HERE / "data" / f"fit_{EV.SET[t]}_reco.npz")["e"][:, j]
        both = np.isfinite(pl) & np.isfinite(E[t]["plain"])
        parity[f"{t}|plain"] = dict(max_abs_diff_over_s68=float(np.abs(pl[both] - E[t]["plain"][both]).max() / EV.s68(pl)))
    # ---- skipped steps and non-finite outputs of every run
    runs = {}
    for b in BASES:
        for c in (0, 3):
            for t in PAR:
                for s in (SEEDS if c == 3 else (1,)):
                    j = json.load(open(str(path(b, c, t, s)) + ".json"))
                    runs[f"{b}|{c}|{t}|{s}"] = {k: j.get(k) for k in ("skipped", "steps", "train_bad", "hold_bad", "test_bad", "train_loss", "hold_loss", "test_loss", "test_s68", "mults", "time_s")}
    # ---- bootstrap cells
    _G.update(D=D, E=E, valid=valid)
    cells = [(t, g, b) for t in PAR for g in EV.REG for b in range(len(EV.BINS))]
    jobs = cells + [(t, "all", None) for t in PAR]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        R = {a: (n, pt_, bs) for a, n, pt_, bs in p.imap_unordered(task, jobs, chunksize=1)}
    # ---- per target tables
    out = dict(meta=dict(date="2026-12-02", units=UNIT, bootstrap_resamples=NB, cells=len(cells), bins=EV.BINS, regions=list(EV.REG), n_tracks={t: int(valid[t].sum()) for t in PAR}, n_nonfinite_excluded=nonfin,
                         rows=ROWS, definition="X+nn{k}: base error + the net's correction of seed k (one net); X+nnM: base + per-track mean of the 5 corrections"),
               checks=dict(parity_cfg0_vs_fixed_fit=parity, runtest_e_vs_base_plus_correction=meta), runs=runs, targets={})
    for t in PAR:
        tt = dict(n=int(valid[t].sum()), s68_all={}, s68_by_pt={})
        pt_ = {r: [R[(t, "all", b)][1][r] if R[(t, "all", b)][1] else np.nan for b in range(len(EV.BINS))] for r in ROWS}
        for r in ROWS:
            tt["s68_all"][r] = R[(t, "all", None)][1][r]
            tt["s68_by_pt"][r] = pt_[r]
        tt["n_by_pt"] = [R[(t, "all", b)][0] for b in range(len(EV.BINS))]
        # gain of the net on each base, all tracks, bootstrap CI (2000 resamples)
        bsA = R[(t, "all", None)][2]
        tt["gain"] = {}
        for b in BASES:
            gm = bsA[b] - bsA[f"{b}+nnM"]
            one = [tt["s68_all"][b] - tt["s68_all"][f"{b}+nn{k}"] for k in SEEDS]
            tt["gain"][b] = dict(mean_prediction=tt["s68_all"][b] - tt["s68_all"][f"{b}+nnM"], mean_prediction_ci95=[float(np.percentile(gm, 2.5)), float(np.percentile(gm, 97.5))],
                                 one_net_mean=float(np.mean(one)), one_net_min=float(min(one)), one_net_max=float(max(one)))
        for X, Y in (("fixrm+nnM", "plain+nnM"), ("fix+nnM", "plain+nnM"), ("fixrm+nnM", "fixrm"), ("fix+nnM", "fix"), ("plain+nnM", "plain"), ("fixrm", "plain+nnM"), ("fix", "plain+nnM")):
            d = bsA[X] - bsA[Y]
            tt.setdefault("diff_all_tracks", {})[f"{X} - {Y}"] = dict(value=tt["s68_all"][X] - tt["s68_all"][Y], ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
        out["targets"][t] = tt
    # ---- W/T/L
    def v(c, X, Y):
        n, _, bs = R[c]
        return "U" if bs is None else verdict(bs, X, Y)
    def count(X, kind, targets=PAR):
        one, mean = pairs(X, kind)
        tot = lambda pr: dict(zip("WTL", [sum(v((t, g, b), *pr) == k for t in targets for g in EV.REG for b in range(len(EV.BINS))) for k in "WTL"]))
        per = [tot(pr) for pr in one]
        if len(one) == 1:
            return dict(one=per[0], mean=tot(mean), n_pairs=1)
        return dict(one_mean={k: float(np.mean([q[k] for q in per])) for k in "WTL"}, one_min={k: min(q[k] for q in per) for k in "WTL"}, one_max={k: max(q[k] for q in per) for k in "WTL"}, per_seed=per, mean=tot(mean))
    wtl = {}
    for b in BASES:
        for X in (b, f"{b}+nn"):
            Xr = X if X == b else f"{b}+nn1"  # pairs() reads the base and net status from the name
            wtl[X] = dict(vs_plain=count(Xr, "plain") if X != "plain" else None,
                          vs_plain_nn3=count(Xr, "plainnn") if X != "plain+nn" else None,
                          vs_fixed_under_net=count(Xr, "base") if X.endswith("+nn") and b != "plain" else None)
    out["wtl"] = wtl
    out["wtl_per_target"] = {t: {X: dict(vs_plain=count(X if X in BASES else f"{X.split('+')[0]}+nn1", "plain", (t,)) if X != "plain" else None,
                                          vs_plain_nn3=count(X if X in BASES else f"{X.split('+')[0]}+nn1", "plainnn", (t,)) if X != "plain+nn" else None,
                                          vs_fixed_under_net=count(f"{X.split('+')[0]}+nn1", "base", (t,)) if X.endswith("+nn") and X != "plain+nn" else None)
                                 for X in ("plain", "plain+nn", "fix", "fix+nn", "fixrm", "fixrm+nn")} for t in PAR}
    # ---- DSP (study D's counting: multiplications x 22 / 108, no synthesis)
    m3 = {t: sum(runs[f"fix|3|{t}|1"]["mults"].values()) for t in PAR}
    nn1 = int(np.ceil(m3["pt"] * 22 / 108))
    assert len(set(m3.values())) == 1
    dsp = dict(plain_fit=392, field_fix_extra=18, removal_extra=195, nn3_16x16_per_parameter=nn1, nn3_mults=m3["pt"], parameters=5)
    dsp["rows_per_parameter"] = {"plain": 392, "plain+nn": 392 + nn1, "fix": 410, "fix+nn": 410 + nn1, "fixrm": 605, "fixrm+nn": 605 + nn1}
    dsp["rows_five_parameters_fit_shared"] = {k: (v_ - (0 if "nn" not in k else nn1)) + (0 if "nn" not in k else 5 * nn1) for k, v_ in dsp["rows_per_parameter"].items()}
    out["dsp"] = dsp
    out["meta"]["pt_net_rows"] = "realizable pT_fit/(1-c/100)" if REAL else "additive e + c (true pT needed)"
    out["meta"]["untestable_cells_lt20_tracks"] = [dict(target=a[0], region=a[1], pt_bin=EV.BINS[a[2]], n=R[a][0]) for a in cells if R[a][2] is None]
    json.dump(out, open(HERE / f"fixed_nets{SUF}.json", "w"), indent=1, default=float)
    write_md(out, R)
    print("wrote fixed_nets%s.json" % SUF, out["meta"]["untestable_cells_lt20_tracks"])


def wt(c):
    if c is None:
        return "-"
    if "one" in c:
        o = c["one"]
        return f"{o['W']}/{o['T']}/{o['L']}"
    return f"{c['one_mean']['W']:.1f}/{c['one_mean']['T']:.1f}/{c['one_mean']['L']:.1f} (W {c['one_min']['W']}-{c['one_max']['W']}, L {c['one_min']['L']}-{c['one_max']['L']})"


def wm(c):
    return "-" if c is None else f"{c['mean']['W']}/{c['mean']['T']}/{c['mean']['L']}"


def write_md(o, R):
    L = []
    P = o["targets"]
    LAB = {"plain": "plain fit", "plain+nn": "plain + NN3", "fix": "fix", "fix+nn": "fix + NN3", "fixrm": "fixrm", "fixrm+nn": "fixrm + NN3"}
    # 1 sigma tables
    for t in PAR:
        tt = P[t]
        L += [f"#### {t} ({UNIT[t]}), {EV.SET[t]}, n = {tt['n']} tracks", "", "| row | 1 sigma, all tracks | " + " | ".join(f"true pT {b} GeV (n {n})" for b, n in zip(EV.BINS, tt["n_by_pt"])) + " |", "|---|---|" + "---|" * 5]
        for b in BASES:
            for kind in ("", "one", "mean"):
                if kind == "" and b == b:
                    r = b
                    L.append(f"| {LAB[b]} | {fmt(tt['s68_all'][r])} | " + " | ".join(fmt(x) for x in tt["s68_by_pt"][r]) + " |")
                elif kind == "one":
                    a = np.array([tt["s68_all"][f"{b}+nn{k}"] for k in SEEDS])
                    bp = np.array([tt["s68_by_pt"][f"{b}+nn{k}"] for k in SEEDS])
                    L.append(f"| {LAB[b + '+nn'] if b != 'plain' else 'plain + NN3'}, one net (mean of 5; min-max) | {fmt(a.mean())} ({fmt(a.min())}-{fmt(a.max())}) | " + " | ".join(f"{fmt(bp[:, i].mean())}" for i in range(5)) + " |")
                elif kind == "mean":
                    r = f"{b}+nnM"
                    L.append(f"| {LAB[b + '+nn']}, 5-seed mean prediction | {fmt(tt['s68_all'][r])} | " + " | ".join(fmt(x) for x in tt["s68_by_pt"][r]) + " |")
        L.append("")
    # gain of the net
    L += ["#### What NN3 still gains (1 sigma of the base minus 1 sigma of base + NN3, all test tracks; 5-seed mean prediction with 95 % bootstrap interval, 2000 resamples; one net = mean of 5, min-max)", "",
          "| parameter (unit) | on the plain fit | on the fixed fit (fix) | on fix + 1 hit removed (fixrm) |", "|---|---|---|---|"]
    for t in PAR:
        g = P[t]["gain"]
        cell = lambda b: f"{fmt(g[b]['mean_prediction'], 3)} [{fmt(g[b]['mean_prediction_ci95'][0], 3)}, {fmt(g[b]['mean_prediction_ci95'][1], 3)}]; one net {fmt(g[b]['one_net_mean'], 3)} ({fmt(g[b]['one_net_min'], 3)}-{fmt(g[b]['one_net_max'], 3)})"
        L.append(f"| {t} ({UNIT[t]}) | {cell('plain')} | {cell('fix')} | {cell('fixrm')} |")
    L.append("")
    L += ["#### Direct differences of 1 sigma, all test tracks (95 % bootstrap interval)", "", "| parameter (unit) | fixrm + NN3 - plain + NN3 | fix + NN3 - plain + NN3 | fixrm + NN3 - fixrm | fix + NN3 - fix | fixrm - plain + NN3 | fix - plain + NN3 |", "|---|---|---|---|---|---|---|"]
    for t in PAR:
        d = P[t]["diff_all_tracks"]
        L.append(f"| {t} ({UNIT[t]}) | " + " | ".join(f"{fmt(d[k]['value'], 3)} [{fmt(d[k]['ci95'][0], 3)}, {fmt(d[k]['ci95'][1], 3)}]" for k in ("fixrm+nnM - plain+nnM", "fix+nnM - plain+nnM", "fixrm+nnM - fixrm", "fix+nnM - fix", "fixrm - plain+nnM", "fix - plain+nnM")) + " |")
    L.append("")
    # W/T/L
    W = o["wtl"]
    L += ["#### W/T/L of 85 testable cells of 100 (5 parameters x 4 abs(eta) regions x 5 true-pT groups; 15 cells have 0 or 3 tracks, not counted), paired bootstrap 95 %, 2000 resamples", "",
          "One net: counts per seed, averaged over the 5 seeds (W and L min-max over seeds). Mean: 5-seed mean prediction. W = row better.", "",
          "| row | vs plain fit | vs plain + NN3 | vs the fixed fit under the net |", "|---|---|---|---|"]
    for b in BASES:
        for X in (b, f"{b}+nn"):
            w = W[X]
            if X.endswith("+nn"):
                L.append(f"| {LAB[X]}, one net | {wt(w['vs_plain'])} | {wt(w['vs_plain_nn3'])} | {wt(w['vs_fixed_under_net'])} |")
                L.append(f"| {LAB[X]}, 5-seed mean | {wm(w['vs_plain'])} | {wm(w['vs_plain_nn3'])} | {wm(w['vs_fixed_under_net'])} |")
            elif X != "plain":
                L.append(f"| {LAB[X]} | {wm(w['vs_plain'])} | one net: {wt(w['vs_plain_nn3'])}; mean: {wm(w['vs_plain_nn3'])} | - |")
    L.append("")
    L += ["#### W/T/L per parameter (17 testable cells each of 20; transition >=135 GeV n = 3, endcap 100-135 and >=135 GeV n = 0), 5-seed mean prediction (net rows) or the net-free fit", "", "| row | reference | " + " | ".join(PAR) + " |", "|---|---|" + "---|" * 5]
    for X in ("plain+nn", "fix", "fix+nn", "fixrm", "fixrm+nn"):
        for ref, key in (("plain fit", "vs_plain"), ("plain + NN3", "vs_plain_nn3"), ("fixed fit under the net", "vs_fixed_under_net")):
            if X == "plain+nn" and key != "vs_plain":
                continue
            if key == "vs_fixed_under_net" and not (X.endswith("+nn") and X != "plain+nn"):
                continue
            L.append(f"| {LAB[X]} | {ref} | " + " | ".join(wm(o["wtl_per_target"][t][X][key]) for t in PAR) + " |")
    L.append("")
    # DSP
    d = o["dsp"]
    L += ["#### DSP (multiplications x 22 / 108, not synthesised)", "",
          f"Counting of study D: plain fit {d['plain_fit']}; field fix +{d['field_fix_extra']} (both steps); one-hit removal +{d['removal_extra']}; NN3 16x16 {d['nn3_16x16_per_parameter']} per parameter ({d['nn3_mults']} multiplications). Five parameters: one fit shared, five nets.", "",
          "| row | one parameter | all five parameters |", "|---|---|---|"]
    for k, lab in (("plain", "plain fit"), ("plain+nn", "plain + NN3"), ("fix", "fixed fit"), ("fix+nn", "fixed fit + NN3"), ("fixrm", "fixed fit + 1 hit removed"), ("fixrm+nn", "fixed fit + 1 hit removed + NN3")):
        L.append(f"| {lab} | {d['rows_per_parameter'][k]} | {d['rows_five_parameters_fit_shared'][k]} |")
    L.append("")
    # checks
    L += ["#### Check: cfg-0 runs against fixed_fit.py, per track (test tracks, both finite)", "", "| target | mode | n finite both | finite in one only (run / fixed_fit.py) | max abs(difference) (unit) | / 1 sigma |", "|---|---|---|---|---|---|"]
    for t in PAR:
        for b in ("fix", "fixrm"):
            c = o["checks"]["parity_cfg0_vs_fixed_fit"][f"{t}|{b}"]
            L.append(f"| {t} | {b} | {c['n_finite_both']} | {c['n_finite_run_only']} / {c['n_finite_fixed_fit_only']} | {c['max_abs_diff']:.3g} {UNIT[t]} | {c['max_abs_diff_over_s68']:.2g} |")
    L.append("")
    L += ["#### Skipped (non-finite loss or gradient) training steps per run, of 8000", "", "| mode | target | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |", "|---|---|---|---|---|---|---|"]
    for b in BASES:
        if b == "plain":
            continue
        for t in PAR:
            L.append(f"| {b} + NN3 | {t} | " + " | ".join(str(o["runs"][f"{b}|3|{t}|{s}"]["skipped"]) for s in SEEDS) + " |")
    L.append("")
    L.append("Reference: plain + NN3 runs (`runs/3_*_16x16_lr0.003_s*`), skipped: " + "; ".join(f"{t} " + ",".join(str(o["runs"][f"plain|3|{t}|{s}"]["skipped"]) for s in SEEDS) for t in PAR) + ". cfg-0 runs train nothing (no steps).")
    L.append("")
    open(HERE / f"fixed_nets_tables{SUF}.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
