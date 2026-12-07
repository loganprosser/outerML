"""manual-gigafitter/stubs: 1 sigma tables and paired-bootstrap W/T/L of the gigafit on the official stubs against the L1 Kalman filters (kf-nn evaluate.py / kf-holistic report.py code, unchanged).
  evaluate_stubs.py g17 [B=400]     gun17 (beam: 39,486 muons with a prompt track, free: 39,616 with an extended track) -> results_g17.json, tables_g17.md
  evaluate_stubs.py pu  [B=400]     PU200 muons, nothing refitted (LUTs, nets, module table frozen from the no-pileup training) -> results_pu.json, tables_pu.md
Rows (error dicts d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4; kf-holistic report.errs): gigafit raw stubs / + Lorentz / + Lorentz + LUT (run_gigafit.py; LUT = kf-nn lut_err: median error per charge sign, |eta| 0.2, |c| octile,
trained on the training sample (trA+trB train part for beam mode, wA+wB train part for d0), frozen), official KF (+ LUT), improved KF K4c (+ LUT), FastFit + net 16x16 and Frankenstein c 16x16 (kf-nn evaluate.models, wide-box d0 nets),
gun17 only: firmware KF (kf-limit report_limit.firmware), kf-holistic final + test-fitted LUT (parity cross-fitted LUT, kf-limit report_limit.load), Cramer-Rao limit L4m (1 sigma of the Gaussian mixture of the per-muon limits, report_limit.mix1s; no W/T/L).
Every row on the same muons: the muons of kf-nn's nn_{test}_c{c}.npz (the Kalman fits succeeded) that every row has a finite value for (+ a firmware track in beam mode, gun17).
W/T/L: 7 pT bins x 4 |eta| regions (all, barrel, transition, endcap) x parameters (beam 4 parameters = 112 cells, free d0 = 28), kf-holistic report.boot / verdict, B resamples, cells with < 20 muons count as T."""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import ndtr

os.environ.setdefault("KFNN_D0", "runs_d0w")
os.environ.setdefault("KFNN_TRD", "nn_wide_train.npz")
import evaluate as KE  # kf-nn
import report as HR  # kf-holistic

HERE = Path(__file__).resolve().parent
RECO = KE.HERE.parents[1] / "reco"
DATA = HERE / "data"
PT, BINS, REG, PAR, UNIT, s68, wrap = HR.PT, HR.BINS, HR.REG, HR.K.PAR, HR.UNIT, HR.s68, HR.wrap
PB, PF = ("z0", "phi", "pt", "eta"), ("d0",)
NAMES = {"a NN 16x16": "FastFit + net (old method) 16x16", "c NN 16x16": "Frankenstein c 16x16"}
G_ROWS = ["gigafit, raw stubs", "gigafit + Lorentz", "gigafit + Lorentz + LUT"]
OFF, IMPL = "official KF", "improved KF + LUT"
ORDER = G_ROWS + ["official KF", "official KF + LUT", "firmware KF", "improved KF", "improved KF + LUT", "kf-holistic final + test-fitted LUT", "FastFit + net (old method) 16x16", "Frankenstein c 16x16", "Cramer-Rao limit (L4m)"]
REFS = (OFF, IMPL)
FINAL = "P2 pre-kink 0.08 at 8cm"
Q84 = 0.8413447460685429
SIGU = dict(d0=1.0, z0=1e-3, phi=1.0, pt=100.0, eta=1.0)
COL = dict(d0=0, z0=1, phi=2, pt=3, eta=4)
_G = {}
SEED = int(os.environ.get("WTL_SEED", 7))  # bootstrap seed of the W/T/L (7 = the reported tables; other seeds = robustness check, files get a _sSEED suffix)
SUF = "" if SEED == 7 else f"_s{SEED}"


def keys(pt, eta, phi, evt=None):
    c = [np.asarray(pt, float), np.asarray(eta, float), np.asarray(phi, float)] + ([] if evt is None else [np.asarray(evt, float)])
    return [tuple(r) for r in np.round(np.stack(c, 1), 5)]


def lookup(D, pt, eta, phi, evt=None):
    """index into the other set's arrays for every muon of D (-1: absent), and the number of duplicate keys in the other set.  Key = (pt, eta, phi) rounded to 1e-5, plus the event number
    when given (PU200: the same signal muon is reused in many events, so the kinematics alone are not unique)"""
    d, dup = {}, 0
    for i, k in enumerate(keys(pt, eta, phi, evt)):
        dup += k in d
        d[k] = i
    return np.array([d.get(k, -1) for k in keys(D["pt"], D["eta"], D["phi"], None if evt is None else D["evt"])]), dup


def take(a, idx):
    return np.where(idx >= 0, a[np.maximum(idx, 0)], np.nan)


def mix1s(sig, par):
    """1 sigma of the Gaussian mixture (kf-limit report_limit.mix1s)"""
    sig = sig[np.isfinite(sig)]
    if len(sig) < 20:
        return np.nan
    lo, hi = 0.0, 4 * sig.max()
    for _ in range(45):
        x = 0.5 * (lo + hi)
        if ndtr(x / sig).mean() < Q84:
            lo = x
        else:
            hi = x
    return float(100 * x / (1 - x * x)) if par == "pt" else float(x)


def my_lut(Dtr, Ptr, D, P, pars):
    Etr, Ete = HR.errs(Dtr, Ptr), HR.errs(D, P)
    return {t: (HR.corrected(Ete[t], HR.lut(Etr[t], Ptr, P), t) if t in pars else np.full(len(D["pt"]), np.nan)) for t in HR.K.PAR}


def load_rows(name, tag):
    f = np.load(DATA / f"rows_{name}_{tag}.npz")
    return {k: f[k] for k in f.files}


def hol_limit_fw(c):
    """kf-holistic final (+ parity-cross-fitted LUT), firmware KF and the L4m limit per muon, on the gun17 jobs (A then B) -> dict of arrays over those muons"""
    D, P, LIM, FW = {}, [], [], {}
    for n in "AB":
        h = np.load(RECO / "kf-holistic" / f"hol_{n}_final.npz")
        lm = np.load(RECO / "kf-limit" / f"lim_{n}.npz")
        assert np.array_equal(h["evt"], lm["evt"]) and np.array_equal(h["tp"], lm["tp"])
        for k in h.files:
            if k not in ("res", "drop", "nh", "rows", "nst"):
                D.setdefault(k, []).append(h[k])
        D.setdefault("evtk", []).append(h["evt"] + (10_000_000 if n == "B" else 0))  # kf-nn's event number (run_feat.jobs_gun17)
        P.append(h["res"][:, c, list(h["rows"]).index(FINAL)])
        LIM.append(lm["sig"][:, c, list(lm["names"]).index("L4m")])
        f = np.load(RECO / "kf-firmware" / f"fw_{n}.npz")
        for k in f.files:
            if f[k].ndim:
                FW.setdefault(k, []).append(f[k])
    D = {k: np.concatenate(v) for k, v in D.items()}
    P, LIM = np.concatenate(P), np.concatenate(LIM)
    FW = {k: np.concatenate(v) for k, v in FW.items()}
    ev = D["evt"].astype(int)
    S = np.isfinite(D[f"off{c}_pt"])
    common = S & np.isfinite(P).all(1)
    Ef = HR.errs(D, P)
    Efl = HR.with_lut(Ef, P, common, ev)
    fk = {tuple(r): i for i, r in enumerate(keys(FW["tp_pt"], FW["tp_eta"], FW["tp_phi"]))}
    idx = np.array([fk.get(tuple(r), -1) for r in keys(D["pt"], D["eta"], D["phi"])])
    found = idx >= 0
    g = lambda k: np.where(found, FW[k][np.maximum(idx, 0)], np.nan)
    has = found & (g("nmatch") > 0) & (g("m_pt") > 0)
    Efw = dict(d0=np.full(len(ev), np.nan), z0=10 * (g("m_z0") - D["z0h"]), phi=1e3 * wrap(g("m_phi") - D["phi"]), pt=100 * (g("m_pt") / D["pt"] - 1), eta=1e4 * (g("m_eta") - D["eta"]))
    Efw = {k: np.where(has, v, np.nan) for k, v in Efw.items()}
    lim = {p: LIM[:, COL[p]] * SIGU[p] for p in PAR}
    lim["pt"] = LIM[:, COL["pt"]]
    return D, Efl, Efw, lim


def prepare(test, mode, extra=None):  # extra(E, idx, pars, D): adds rows (evaluate_nets.py) before the common set is formed
    """-> ctx: D (base muons), E {row: error dict}, common mask, lim (per-muon limit arrays or None), idx_my (index of every base muon into the gigafit dump), notes"""
    beam = mode == "beam"
    c = 0 if beam else 1
    pars = PB if beam else PF
    D, E, _ = KE.models(test, mode)
    keep = {OFF: E[OFF], "official KF + LUT": E["official KF + LUT"], "improved KF": E["improved KF"], IMPL: E[IMPL]}
    keep |= {NAMES[k]: E[k] for k in NAMES}
    E, notes = keep, {}
    sets = dict(g17="g17", pu="pu")[test]
    idx, dup = lookup(D, *(np.load(DATA / f"{sets}_{c}.npz")[k] for k in ("pt", "eta", "phi", "evt")))
    notes["missing_in_my_dump"], notes["duplicate_keys"] = int((idx < 0).sum()), dup
    Ps = {}
    for tag, nm in (("raw", G_ROWS[0]), ("lor", G_ROWS[1])):
        r = load_rows(f"{sets}_{c}", tag)
        Ps[tag] = np.stack([take(r["par"][:, j], idx) for j in range(5)], 1)
        E[nm] = HR.errs(D, Ps[tag])
        E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in E[nm].items()}
    tr = np.load(DATA / ("tr_0.npz" if beam else "w_1.npz"))
    rt = load_rows("tr_0" if beam else "w_1", "lor")
    train = ((tr["evt"] // 7) % 10 != 0) & np.isfinite(rt["par"]).all(1)  # kf-nn holdout split: hold = (evt // 7) % 10 == 0
    Dtr = {k: tr[k][train] for k in ("pt", "eta", "phi", "d0h", "z0h")}
    notes["lut_training_tracks"] = int(train.sum())
    E[G_ROWS[2]] = my_lut(Dtr, rt["par"][train], D, Ps["lor"], pars)
    lim = None
    if test == "g17":
        Dh, Efl, Efw, limh = hol_limit_fw(c)
        ih, dup = lookup(D, Dh["pt"], Dh["eta"], Dh["phi"], Dh["evtk"])
        notes["missing_in_holistic"], notes["duplicate_keys_holistic"] = int((ih < 0).sum()), dup
        E["kf-holistic final + test-fitted LUT"] = {t: take(v, ih) for t, v in Efl.items()}
        if beam:
            E["firmware KF"] = {t: take(v, ih) for t, v in Efw.items()}
        lim = {p: take(v, ih) for p, v in limh.items()}
    if extra:
        extra(E, idx, pars, D)
    common = np.ones(len(D["pt"]), bool)
    for nm, e in E.items():
        for p in pars:
            common &= np.isfinite(e[p])
    if lim is not None:
        for p in pars:
            common &= np.isfinite(lim[p])
    notes["n_base"], notes["n_common"] = int(len(common)), int(common.sum())
    ctx = dict(D=D, E=E, common=common, lim=lim, idx=idx, notes=notes, pars=pars, mode=mode)
    return ctx


def sigma_tables(ctx):
    D, E, common, pars, lim = ctx["D"], ctx["E"], ctx["common"], ctx["pars"], ctx["lim"]
    out = {}
    for nm, e in E.items():
        out[nm] = {f"{p}|{g}|{BINS[b]}": s68(e[p][common & HR.cell_mask(D, g, b)]) for p in pars for g in REG for b in range(len(BINS))}
    if lim is not None:
        out["Cramer-Rao limit (L4m)"] = {f"{p}|{g}|{BINS[b]}": mix1s(lim[p][common & HR.cell_mask(D, g, b)], p) for p in pars for g in REG for b in range(len(BINS))}
    out["_n_cell"] = {f"{g}|{BINS[b]}": int((common & HR.cell_mask(D, g, b)).sum()) for g in REG for b in range(len(BINS))}
    return out


def wtl_task(a):
    row, ref, nb = a
    HR.NB = nb
    ctx = _G["ctx"]
    D, E, common, pars = ctx["D"], ctx["E"], ctx["common"], ctx["pars"]
    rng = np.random.default_rng(SEED)
    cnt, cells = {"W": 0, "T": 0, "L": 0}, {}
    for g in REG:
        for p in pars:
            for b in range(len(BINS)):
                m = common & HR.cell_mask(D, g, b)
                d = HR.boot(E[row][p][m], E[ref][p][m], rng)
                v = HR.verdict(d) if np.isfinite(d[0]) else "T"
                cnt[v] += 1
                cells[f"{p}|{g}|{BINS[b]}"] = (v, None if not np.isfinite(d[3]) else round(float(d[3]), 4))
    return (row, ref), cnt, cells


def wtl(ctx, rows, nb, refs=REFS):
    _G["ctx"] = ctx
    tasks = [(r, f, nb) for r in rows for f in refs if r != f and r in ctx["E"]]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        out = p.map(wtl_task, tasks, chunksize=1)
    return {f"{r} vs {f}": dict(count=c, cells=cl) for (r, f), c, cl in out}


def per_param(res, pars):
    out = {}
    for k, v in res.items():
        pp = {p: {"W": 0, "T": 0, "L": 0} for p in pars}
        for ck, (vv, _) in v["cells"].items():
            pp[ck.split("|")[0]][vv] += 1
        out[k] = pp
    return out


def md_tables(res, test):
    L = []
    for mode in ("beam", "free"):
        r = res[mode]
        pars = PB if mode == "beam" else PF
        rows = [n for n in ORDER if n in r["sigma"]]
        L.append(f"\n## {test} {mode} mode: {r['notes']['n_common']} muons common to every row (of {r['notes']['n_base']} with kf-nn fit products)\n")
        L.append("muons per pT bin (all |eta|): " + ", ".join(f"{b} {r['sigma']['_n_cell'][f'all|{b}']}" for b in BINS) + "\n")
        for g in REG:
            L.append(f"\n### 1 sigma, |eta| {g}\n")
            for p in pars:
                L.append(f"\n{p} [{UNIT[p]}]\n\n| model | " + " | ".join(f"{b} GeV" for b in BINS) + " |\n|---|" + "---|" * len(BINS))
                for nm in rows:
                    L.append(f"| {nm} | " + " | ".join(f"{r['sigma'][nm][f'{p}|{g}|{b}']:.4g}" for b in BINS) + " |")
        L.append(f"\n### W/T/L (better / tie / worse, paired bootstrap B={res['B']}; {'112' if mode == 'beam' else '28'} cells)\n")
        refs = [f for f in REFS]
        L.append("| model | " + " | ".join(f"vs {f}" for f in refs) + " |\n|---|" + "---|" * len(refs))
        for nm in rows:
            if all(f"{nm} vs {f}" in r["wtl"] or nm == f for f in refs) and nm in ORDER and nm != "Cramer-Rao limit (L4m)":
                L.append(f"| {nm} | " + " | ".join("-" if nm == f else "{W}/{T}/{L}".format(**r["wtl"][f"{nm} vs {f}"]["count"]) for f in refs) + " |")
        L.append(f"\n### W/T/L per parameter vs {IMPL} ({len(REG) * len(BINS)} cells each)\n")
        L.append("| model | " + " | ".join(pars) + " |\n|---|" + "---|" * len(pars))
        for nm in rows:
            k = f"{nm} vs {IMPL}"
            if k in r["wtl_param"]:
                L.append(f"| {nm} | " + " | ".join("{W}/{T}/{L}".format(**r["wtl_param"][k][p]) for p in pars) + " |")
    return "\n".join(L)


def summary_md(res):
    """kf-nn section 4.1 layout: all |eta|, 2-5 GeV and >=135 GeV, all five parameters (beam rows for z0, phi, pT, eta, free rows for d0)"""
    cols = [(p, b) for p in ("pt", "z0", "phi", "eta", "d0") for b in (BINS[0], BINS[-1])]
    hdr = "| model | " + " | ".join(f"{p} {b} GeV [{UNIT[p]}]" for p, b in cols) + " |\n|---|" + "---|" * len(cols)
    rows = [n for n in ORDER if n in res["beam"]["sigma"] or n in res["free"]["sigma"]]
    out = [hdr]
    for nm in rows:
        v = []
        for p, b in cols:
            m = "beam" if p != "d0" else "free"
            s = res[m]["sigma"].get(nm, {}).get(f"{p}|all|{b}")
            v.append("-" if s is None or not np.isfinite(s) else f"{s:.4g}")
        out.append(f"| {nm} | " + " | ".join(v) + " |")
    return "\n".join(out)


def main():
    test = sys.argv[1]
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    res = dict(test=test, B=nb)
    for mode in ("beam", "free"):
        ctx = prepare(test, mode)
        r = dict(notes=ctx["notes"], sigma=sigma_tables(ctx))
        rows = [n for n in ORDER if n in ctx["E"]]
        r["wtl"] = wtl(ctx, rows, nb)
        r["wtl_param"] = per_param(r["wtl"], ctx["pars"])
        res[mode] = r
        print(mode, ctx["notes"], flush=True)
        for k, v in r["wtl"].items():
            c = v["count"]
            print(f"  {k}: {c['W']}/{c['T']}/{c['L']}")
    (HERE / f"results_{test}{SUF}.json").write_text(json.dumps(res, default=float))
    (HERE / f"tables_{test}{SUF}.md").write_text("### 1 sigma, all |eta|, 2-5 GeV and >= 135 GeV (beam muons for z0, phi, pT, eta; free muons for d0)\n\n" + summary_md(res) + "\n" + md_tables(res, test))


if __name__ == "__main__":
    main()
