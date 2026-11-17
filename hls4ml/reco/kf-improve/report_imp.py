"""kf-improve report: per-row 1 sigma tables, bias LUT (event-parity cross-fit, as kf-holistic/report.py), W/T/L grids (paired bootstrap, B draws) against
the official KF, the official KF + same LUT and the kf-holistic final pipeline (without / with LUT), for all / odd / even events.
Usage (run.sh): report_imp.py SETS OUT [B]   SETS = comma list of imp_{A,B}_{set}.npz; OUT = output prefix
Reuses kf-holistic/report.py (lut, with_lut, boot, verdict, errs, off_err, cell_mask), unchanged."""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import report as HR  # kf-holistic/report.py (functions only; its main() is guarded)

HERE = Path(__file__).resolve().parent
HOL = HERE.parent / "kf-holistic"
PT, BINS, PAR, UNIT, REG, s68, wrap = K.PT, K.BINS, K.PAR, K.UNIT, K.REG, K.s68, K.wrap
FINAL = "P2 pre-kink 0.08 at 8cm"
IPR_H, X_OUT, ST_R = 3.8112 * 2.99792458e10 / 1e13, 0.0114192, 1.0449e-6


def load(sets):
    D, rows = {}, {}
    for n in "AB":
        base = None
        seen = set()
        files = [np.load(HERE / f"imp_{n}_{t}.npz") for t in sets] + [np.load(HOL / f"hol_{n}_final.npz")]
        for f in files:
            if base is None:
                base = f
                for k in f.files:
                    if k not in ("res", "drop", "nh", "rows", "port", "portrows", "qref", "nst"):
                        D.setdefault(k, []).append(f[k])
                D.setdefault("nst", []).append(f["nst"])
            else:
                assert np.array_equal(f["evt"], base["evt"]) and np.array_equal(f["tp"], base["tp"])
            for i, r in enumerate(f["rows"]):
                if str(r) == FINAL and f is not files[-1]:
                    continue
                if f is files[-1] and str(r) != FINAL:
                    continue
                if str(r) in seen:
                    continue
                seen.add(str(r))
                rows.setdefault(str(r), []).append(f["res"][:, :, i])
            if "port" in f.files and f is files[0]:
                for i, r in enumerate(f["portrows"]):
                    P = f["port"][:, :, i]  # [N, 2, 7]
                    for nm, q in ((f"{str(r)[:2]} port float", False), (f"{str(r)[:2]} port quantised", True)):
                        if str(r)[:2] not in ("P0", "P1", "P4"):
                            continue
                        out = np.full((len(P), 2, 5), np.nan)
                        qpt, phi, z0, tl, d0 = (P[:, :, k] for k in range(5))
                        if q:
                            ri = (np.floor(IPR_H * np.abs(qpt) / ST_R) + 0.5) * ST_R
                            cc = 1 / (X_OUT / ri)
                            tl = (np.floor(tl * 512) + 0.5) / 512
                            z0 = (np.floor(z0 / 0.05859375) + 0.5) * 0.05859375
                            d0 = (np.floor(d0 / 0.0024414) + 0.5) * 0.0024414
                        else:
                            cc = np.abs(qpt)
                        out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3], out[:, :, 4] = cc, np.arcsinh(tl), phi, -d0, z0
                        rows.setdefault(nm, []).append(out)
    D = {k: np.concatenate(v) for k, v in D.items()}
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    return D, rows


_G = {}


def task(a):
    mode, oname, rname, sel, B = a
    HR.NB = B
    E, common, D = _G["E"][mode], _G["common"][mode], _G["D"]
    ev = D["evt"].astype(int)
    cm = common & (ev % 2 == (0 if sel == "even" else 1)) if sel != "all" else common
    rng = np.random.default_rng(7)
    pars = PAR if mode == "free" else ("z0", "phi", "pt", "eta")
    cnt = {"W": 0, "T": 0, "L": 0}
    cells = {}
    for gq in REG:
        for p in pars:
            for b in range(len(BINS)):
                m = cm & HR.cell_mask(D, gq, b)
                d = HR.boot(E[oname][p][m], E[rname][p][m], rng)
                v = HR.verdict(d)
                cnt[v] += 1
                cells[f"{gq}|{p}|{BINS[b]}"] = (v, round(float(d[3]), 4), int(m.sum()))
    return (mode, oname, rname, sel), cnt, cells


def main():
    sets, out_pref = sys.argv[1].split(","), sys.argv[2]
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    D, rows = load(sets)
    ev = D["evt"].astype(int)
    n = len(ev)
    names = list(rows)
    res = {"n_muons": n, "rows": names}
    E_all, common_all = {}, {}
    md = []
    for mode, c in (("beam", 0), ("free", 1)):
        S = np.isfinite(D[f"off{c}_pt"])
        P = {nm: rows[nm][:, c] for nm in names}
        E = {"official KF": HR.off_err(D, c)}
        for nm in names:
            E[nm] = HR.errs(D, P[nm])
        
        keyrows = [nm for nm in names if nm[0] in "KXS" or nm == FINAL]
        common = S & np.all([np.isfinite(P[nm]).all(1) for nm in names], axis=0)
        for nm in keyrows:
            E[nm + " + LUT"] = HR.with_lut(E[nm], P[nm], common, ev)
        po = np.stack([np.sign(P[FINAL][:, 0]) * 0.3 * 3.8 / (100 * D[f"off{c}_pt"]), D[f"off{c}_eta"], np.zeros(n), np.zeros(n), np.zeros(n)], 1)
        E["official KF + LUT"] = HR.with_lut(E["official KF"], po, common, ev)
        E_all[mode], common_all[mode] = E, common
        pars = PAR if mode == "free" else ("z0", "phi", "pt", "eta")
        res[mode] = dict(n_official=int(S.sum()), n_common=int(common.sum()), failed={nm: int((S & ~np.isfinite(P[nm]).all(1)).sum()) for nm in names})
        shown = ["official KF", "official KF + LUT"] + [nm for nm in names] + [nm + " + LUT" for nm in keyrows]
        res[mode]["rows_s68"] = {}
        for sel in ("all", "odd", "even"):
            cm = common & (ev % 2 == (0 if sel == "even" else 1)) if sel != "all" else common
            ncell = {f"{gq}|{BINS[b]}": int((cm & HR.cell_mask(D, gq, b)).sum()) for gq in REG for b in range(len(BINS))}
            res[mode]["n_cell_" + sel] = ncell
            res[mode]["rows_s68"][sel] = {nm: {f"{p}|{gq}|{BINS[b]}": s68(E[nm][p][cm & HR.cell_mask(D, gq, b)]) for p in pars for gq in REG for b in range(len(BINS))} for nm in shown}
            res[mode].setdefault("median", {})[sel] = {nm: {f"{p}|{gq}|{BINS[b]}": float(np.nanmedian(E[nm][p][cm & HR.cell_mask(D, gq, b)])) for p in pars for gq in REG for b in range(len(BINS))} for nm in ["official KF", FINAL, FINAL + " + LUT"]}
        for gq in REG:
            for sel in ("all",):
                md.append(f"\n### mode {mode}, |eta| {gq}, sel {sel}: muons per bin " + ", ".join(f"{BINS[b]}: {res[mode]['n_cell_all'][f'{gq}|{BINS[b]}']}" for b in range(len(BINS))) + "\n")
                for p in pars:
                    md.append(f"\n{p} [{UNIT[p]}] 1 sigma\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                    for nm in shown:
                        md.append(f"| {nm} | " + " | ".join(f"{res[mode]['rows_s68']['all'][nm][f'{p}|{gq}|{BINS[b]}']:.4g}" for b in range(len(BINS))) + " |")
    _G.update(E=E_all, common=common_all, D=D)
    # grids
    tasks = []
    key_noLUT = [nm for nm in names if nm[0] in "KXS"]
    comps = []
    for nm in key_noLUT:
        comps += [(nm, "official KF"), (nm + " + LUT", "official KF + LUT"), (nm + " + LUT", "official KF"), (nm + " + LUT", FINAL + " + LUT"), (nm, FINAL)]
    comps += [(FINAL + " + LUT", "official KF"), (FINAL + " + LUT", "official KF + LUT")]
    comps += [(nm, "official KF") for nm in names if nm.startswith("P") and nm != FINAL]
    comps += [(nm, "K0 default info") for nm in names if nm.startswith("P4")]
    # chain: each main row vs previous
    chain = [nm for nm in names if nm[0] == "K"]
    comps += [(b, a) for a, b in zip(chain[:-1], chain[1:])] + [(b + " + LUT", a + " + LUT") for a, b in zip(chain[:-1], chain[1:])]
    K4N = "K4 +material before first stub (RTS)"
    comps += [(nm + " + LUT", K4N + " + LUT") for nm in names if nm[0] == "S"] + [(nm, K4N) for nm in names if nm[0] == "S"]
    comps = list(dict.fromkeys(comps))
    for mode in ("beam", "free"):
        for (o, r) in comps:
            for sel in ("all", "odd", "even"):
                tasks.append((mode, o, r, sel, B))
    with Pool(min(int(os.environ.get("RI_PROCS", 20)), 24), ) as p:
        out = p.map(task, tasks, chunksize=1)
    res["grids"] = {"|".join(k): dict(count=c, cells=cells) for k, c, cells in out}
    (HERE / f"{out_pref}.json").write_text(json.dumps(res, default=float))
    (HERE / f"{out_pref}_tables.md").write_text("\n".join(md))
    lines = ["| mode | ours | vs | all W/T/L | odd W/T/L | even W/T/L |", "|---|---|---|---|---|---|"]
    seen = []
    for (mode, o, r, sel), c, cells in out:
        if sel != "all":
            continue
        g = lambda s: res["grids"]["|".join((mode, o, r, s))]["count"]
        f = lambda s: f"{g(s)['W']}/{g(s)['T']}/{g(s)['L']}"
        lines.append(f"| {mode} | {o} | {r} | {f('all')} | {f('odd')} | {f('even')} |")
    (HERE / f"{out_pref}_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
