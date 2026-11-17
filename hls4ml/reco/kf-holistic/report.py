"""kf-holistic report: tables of every row, win/lose grids with a paired bootstrap, medians, failures.
Usage (cluster, run.sh):  report.py TAGS FINAL [--lut ROW1;ROW2] [--out PREFIX] [--part all|even|odd] [--sel all|even|odd] [--chain ROWA;ROWB;...]
  TAGS   comma list of row sets (hol_{A,B}_{tag}.npz); FINAL = name of the final row (it is also shown with the LUT)
1 sigma = (P84.13 - P15.87)/2 of (estimate - TP truth); d0 um, z0 mm, phi mrad, pT % of true pT, eta 1e-4 (as kf-compare/report.py).
beam mode: official prompt track (coll 0), ours = prompt stubs + beam line d0 = 0 +- 10 um; free mode: extended track (coll 1), free d0.
LUT: median error per (charge sign of c, |eta| bin 0.2, |c| octile of the training tracks) of the row, event-parity cross-fitted (even tracks train the table for odd ones and vice versa).
Win/lose: paired bootstrap over muons (B draws); cell = W if the 95% interval of (sigma_ours - sigma_KF) is < 0, L if > 0, T (tie) otherwise.
Writes PREFIX_tables.md, PREFIX_grids.md, PREFIX.json."""
import json
import sys
from pathlib import Path

import numpy as np

import common as K

HERE = Path(__file__).resolve().parent
FW = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-firmware")
PT, BINS, PAR, UNIT, REG, s68, wrap = K.PT, K.BINS, K.PAR, K.UNIT, K.REG, K.s68, K.wrap
NB = 400


def load(tags, part):
    D, rows = {}, {}
    for n in "AB":
        base = None
        for tag in tags:
            f = np.load(HERE / f"hol_{n}_{tag}{'' if part == 'all' else '_' + part}.npz")
            if base is None:
                base = f
                for k in f.files:
                    if k not in ("res", "drop", "nh", "rows"):
                        D.setdefault(k, []).append(f[k])
                D.setdefault("sample", []).append(np.full(len(f["pt"]), n))
            else:
                assert np.array_equal(f["evt"], base["evt"]) and np.array_equal(f["tp"], base["tp"])
            for i, r in enumerate(f["rows"]):
                rows.setdefault(str(r), []).append(f["res"][:, :, i])
                rows.setdefault("nh|" + str(r), []).append(f["nh"][:, :, i])
                rows.setdefault("drop|" + str(r), []).append(f["drop"][:, :, i])
    D = {k: np.concatenate(v) for k, v in D.items()}
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    return D, rows


def errs(D, p):
    c, eta, phi, d0, z0 = p.T
    return dict(d0=1e4 * (d0 + D["d0h"]), z0=10 * (z0 - D["z0h"]), phi=1e3 * wrap(phi - D["phi"]), pt=100 * (1 / np.abs(c) / D["pt"] - 1), eta=1e4 * (eta - D["eta"]))


def off_err(D, c):
    g = lambda k: D[f"off{c}_{k}"]
    return dict(d0=1e4 * (g("d0") - D["d0h"]) if c == 1 else np.full(len(D["pt"]), np.nan), z0=10 * (g("z0") - D["z0h"]), phi=1e3 * wrap(g("phi") - D["phi"]),
                pt=100 * (g("pt") / D["pt"] - 1), eta=1e4 * (g("eta") - D["eta"]))


def lut(e_tr, p_tr, p_te, eta_only=False):
    ok = np.isfinite(e_tr) & np.isfinite(p_tr).all(1)
    if not ok.any():
        return np.zeros(len(p_te))
    edges = np.quantile(np.abs(p_tr[ok, 0]), np.linspace(0, 1, 9)[1:-1])
    key = lambda p: (np.nan_to_num(p[:, 0]) > 0) * 1000 + np.minimum(np.nan_to_num(np.abs(p[:, 1])) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.nan_to_num(np.abs(p[:, 0])))
    if eta_only:  # one entry per |eta| slice of 0.2 (no charge, no curvature key)
        key = lambda p: np.minimum(np.nan_to_num(np.abs(p[:, 1])) // 0.2, 13).astype(int)
    k, y = key(p_tr[ok]), e_tr[ok]
    m = {u: float(np.median(y[k == u])) for u in np.unique(k)}
    return np.array([m.get(u, 0.0) for u in key(p_te)])


def corrected(e, m, t):
    return 100 * ((1 + e / 100) / (1 + m / 100) - 1) if t == "pt" else e - m


def with_lut(base, pb, common, ev, eta_only=False):
    """parity cross-fitted LUT on error dict `base` keyed by params pb [N,5] -> error dict (NaN outside common)"""
    out = {t: np.full(len(ev), np.nan) for t in PAR}
    for t in PAR:
        for p_ in (0, 1):
            mtr, mte = common & (ev % 2 == p_), common & (ev % 2 != p_)
            out[t][mte] = corrected(base[t][mte], lut(np.where(mtr, base[t], np.nan), pb, pb[mte], eta_only), t)
    return out


def cell_mask(D, g, b):
    lo, hi = PT[b], PT[b + 1]
    return REG[g](D["eta"]) & (D["pt"] >= lo) & (D["pt"] < hi)


def boot(ea, eb, rng):
    """paired bootstrap of s68(a) - s68(b) over the same resampled muons -> (diff, lo, hi, ratio)"""
    ok = np.isfinite(ea) & np.isfinite(eb)
    ea, eb = ea[ok], eb[ok]
    n = len(ea)
    if n < 20:
        return np.nan, np.nan, np.nan, np.nan
    d0 = s68(ea) - s68(eb)
    ds = np.empty(NB)
    for i in range(NB):
        ix = rng.integers(0, n, n)
        ds[i] = np.diff(np.percentile(ea[ix], [15.87, 84.13]))[0] / 2 - np.diff(np.percentile(eb[ix], [15.87, 84.13]))[0] / 2
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, lo, hi, s68(ea) / s68(eb)


def verdict(d):
    return "W" if d[2] < 0 else ("L" if d[1] > 0 else "T")


def main():
    a = sys.argv[1:]
    tags, final = a[0].split(","), a[1]
    lutrows = a[a.index("--lut") + 1].split(";") if "--lut" in a else [final]
    out_pref = a[a.index("--out") + 1] if "--out" in a else "final"
    part = a[a.index("--part") + 1] if "--part" in a else "all"
    sel = a[a.index("--sel") + 1] if "--sel" in a else "all"  # evaluate only even/odd-event muons (LUTs are still cross-fitted on all muons)
    chain = a[a.index("--chain") + 1].split(";") if "--chain" in a else []
    D, rows = load(tags, part)
    names = [k for k in rows if not k.startswith(("nh|", "drop|"))]
    n = len(D["pt"])
    ev = D["evt"].astype(int)
    rng = np.random.default_rng(7)
    res, md, gm, grids = {}, [], [], {}
    # firmware KF per muon (kf-firmware/fw_{A,B}.npz, matched by TP (pt, eta, phi) as kf-firmware/compare.py)
    fwd = {}
    key = lambda pt, eta, phi: np.stack([np.round(pt, 4), np.round(eta, 4), np.round(phi, 4)], 1)
    F = {}
    for s in "AB":
        f = np.load(FW / f"fw_{s}.npz")
        for k in f.files:
            if f[k].ndim:
                F.setdefault(k, []).append(f[k])
    F = {k: np.concatenate(v) for k, v in F.items()}
    fk = {tuple(r): i for i, r in enumerate(key(F["tp_pt"], F["tp_eta"], F["tp_phi"]))}
    idx = np.array([fk.get(tuple(r), -1) for r in key(D["pt"], D["eta"], D["phi"])])
    found = idx >= 0
    g = lambda k: np.where(found, F[k][np.maximum(idx, 0)], np.nan)
    has_fw = found & (g("nmatch") > 0) & (g("m_pt") > 0)
    E_fw = dict(d0=np.full(n, np.nan), z0=10 * (g("m_z0") - D["z0h"]), phi=1e3 * wrap(g("m_phi") - D["phi"]), pt=100 * (g("m_pt") / D["pt"] - 1), eta=1e4 * (g("m_eta") - D["eta"]))
    for k in E_fw:
        E_fw[k] = np.where(has_fw, E_fw[k], np.nan)
    res["n_muons"] = n
    for mode, c in (("beam", 0), ("free", 1)):
        S = np.isfinite(D[f"off{c}_pt"])
        P = {nm: rows[nm][:, c] for nm in names}
        E = {"official KF": off_err(D, c)}
        for nm in names:
            E[nm] = errs(D, P[nm])
        failed = {nm: int((S & ~np.isfinite(P[nm]).all(1)).sum()) for nm in names}
        common = S & np.all([np.isfinite(P[nm]).all(1) for nm in names], axis=0)
        # LUT rows
        for nm in lutrows:
            E[nm + " + LUT"] = with_lut(E[nm], P[nm], common, ev)
        E[final + " + LUT (|eta| only)"] = with_lut(E[final], P[final], common, ev, True)
        po = np.stack([np.sign(P[final][:, 0]) * 0.3 * 3.8 / (100 * D[f"off{c}_pt"]), D[f"off{c}_eta"], np.zeros(n), np.zeros(n), np.zeros(n)], 1)
        E["official KF + LUT"] = with_lut(E["official KF"], po, common, ev)
        fin = final + " + LUT"
        if sel != "all":
            common = common & (ev % 2 == (0 if sel == "even" else 1))
        res[mode] = dict(n_official=int(S.sum()), n_common=int(common.sum()), failed=failed, n_missing_official_track=int((~S).sum()))
        shown = ["official KF", "official KF + LUT"] + names + [nm + " + LUT" for nm in lutrows] + [final + " + LUT (|eta| only)"]
        shown = list(dict.fromkeys(shown))
        pars = PAR if mode == "free" else ("z0", "phi", "pt", "eta")
        ncell = {f"{gq}|{BINS[b]}": int((common & cell_mask(D, gq, b)).sum()) for gq in REG for b in range(len(BINS))}
        res[mode]["n_cell"] = ncell
        res[mode]["rows"] = {nm: {f"{p}|{gq}|{BINS[b]}": s68(E[nm][p][common & cell_mask(D, gq, b)]) for p in pars for gq in REG for b in range(len(BINS))} for nm in shown}
        res[mode]["median"] = {nm: {f"{p}|{gq}|{BINS[b]}": float(np.nanmedian(E[nm][p][common & cell_mask(D, gq, b)])) for p in pars for gq in REG for b in range(len(BINS))} for nm in ["official KF", final, fin]}
        for gq in REG:
            md.append(f"\n### mode {mode}, |eta| {gq}: {res[mode]['n_official']} muons with an official genuine track, {int(common.sum())} common to all rows\n")
            md.append("muons per bin: " + ", ".join(f"{BINS[b]}: {ncell[f'{gq}|{BINS[b]}']}" for b in range(len(BINS))) + "\n")
            for p in pars:
                md.append(f"\n{p} [{UNIT[p]}]  (1 sigma)\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                for nm in shown:
                    md.append(f"| {nm} | " + " | ".join(f"{res[mode]['rows'][nm][f'{p}|{gq}|{BINS[b]}']:.4g}" for b in range(len(BINS))) + " |")
            md.append("\nmedian error (bias), final row without / with LUT and official KF\n")
            for p in pars:
                md.append(f"\n{p} [{UNIT[p]}] median\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                for nm in ("official KF", final, fin):
                    md.append(f"| {nm} | " + " | ".join(f"{res[mode]['median'][nm][f'{p}|{gq}|{BINS[b]}']:+.4g}" for b in range(len(BINS))) + " |")
        # win/lose grids
        refs = {"official KF": (E["official KF"], common), "official KF + LUT (fairness)": (E["official KF + LUT"], common)}
        if mode == "beam":
            cf = common & has_fw
            refs["firmware KF (bit-accurate; muons also with a firmware track)"] = (E_fw, cf)
        for rname, (Er, cm) in refs.items():
            for oname in (fin, final):
                if rname.startswith("firmware") and oname == final:
                    pass
                cnt = {"W": 0, "T": 0, "L": 0}
                gm.append(f"\n### {mode} mode: {oname}  vs  {rname}\n\nCell = verdict (ratio ours/KF of 1 sigma). Ties: 95% bootstrap interval of the difference contains 0 (B={NB} paired draws, same muons). muons common: {int(cm.sum())}.\n")
                for gq in REG:
                    gm.append(f"\n|eta| {gq}\n\n| par | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                    for p in pars:
                        cells = []
                        for b in range(len(BINS)):
                            m = cm & cell_mask(D, gq, b)
                            d = boot(E[oname][p][m], Er[p][m], rng)
                            v = verdict(d)
                            cnt[v] += 1
                            grids[f"{mode}|{oname}|{rname}|{p}|{gq}|{BINS[b]}"] = dict(v=v, ratio=d[3], diff=d[0], lo=d[1], hi=d[2], n=int(m.sum()))
                            cells.append(f"{v} {d[3]:.3f}")
                        gm.append(f"| {p} | " + " | ".join(cells) + " |")
                gm.append(f"\nsummary {mode} | {oname} vs {rname}: W {cnt['W']}, T {cnt['T']}, L {cnt['L']} of {sum(cnt.values())} cells\n")
                res[mode].setdefault("grid_summary", {})[f"{oname} vs {rname}"] = cnt
        if chain:
            cm_ = []
            cm_.append(f"\n### {mode} mode, step gains (each row vs the previous one in the chain, paired bootstrap, |eta| all): ratio of 1 sigma and verdict (W = better)\n")
            for p in pars:
                cm_.append(f"\n{p}\n\n| step | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                for r0, r1 in zip(chain[:-1], chain[1:]):
                    cells = []
                    for b in range(len(BINS)):
                        m = common & cell_mask(D, "all", b)
                        d = boot(E[r1][p][m], E[r0][p][m], rng)
                        cells.append(f"{verdict(d)} {d[3]:.3f}")
                        grids[f"chain|{mode}|{r0}|{r1}|{p}|{BINS[b]}"] = dict(v=verdict(d), ratio=d[3])
                    cm_.append(f"| {r0} -> {r1} | " + " | ".join(cells) + " |")
            gm.extend(cm_)
    (HERE / f"{out_pref}_tables.md").write_text("\n".join(md))
    (HERE / f"{out_pref}_grids.md").write_text("\n".join(gm))
    res["grids"] = grids
    (HERE / f"{out_pref}.json").write_text(json.dumps(res, indent=1, default=float))
    for mode in ("beam", "free"):
        print(mode, {k: res[mode][k] for k in ("n_official", "n_common", "failed")})
        print(json.dumps(res[mode].get("grid_summary", {}), indent=1))


if __name__ == "__main__":
    main()
