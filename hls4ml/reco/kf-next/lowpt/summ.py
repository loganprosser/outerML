"""kf-next/lowpt: summary of truth.py against the holistic final fit (kf-holistic 'P2 pre-kink 0.08 at 8cm', beam mode, + its parity cross-fitted LUT).
Per pT bin x |eta| region, 1 sigma = (P84.13 - P15.87)/2 [% of pT]:
  fit        pT error of the fit + LUT
  ct         pT a perfect constant-curvature fit of the true OT trajectory would return (energy loss + field map), same LUT procedure
  e_only     energy loss alone: p averaged over the OT lower hits / p at the vertex
  b_only     field alone: B0 / mean bending field over the OT lower hits
  fit - ct   fit error after removing the per-muon ct (an oracle that knows energy loss and field per muon)
Kinks: realised / model Highland width per class (1 sigma of the realised angle x p over the model theta0 x p), tails beyond 3 model widths.
Writes summ.json, summ.md.  Run: bash run.sh summ.py"""
import json
import pickle
from pathlib import Path

import numpy as np

import common as K
import fits as FT
import report as RP  # kf-holistic report: lut()

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"
ROW = "P2 pre-kink 0.08 at 8cm"
T = pickle.load(open(HOL / "modtab.pkl", "rb"))
s68 = K.s68
PT, BINS, REG = K.PT, K.BINS, K.REG


def load():
    M, S = {}, {}
    for n in "AB":
        z = np.load(HERE / f"truth_{n}.npz")
        for k in z.files:
            (M if k.startswith("mu_") else S).setdefault(k[3:] if k.startswith("mu_") else k, []).append(z[k])
        h = np.load(HOL / f"hol_{n}_final.npz")
        r = list(map(str, h["rows"])).index(ROW)
        hk = h["evt"] * 1000 + h["tp"]
        mk = z["mu_key"]
        pos = {k: i for i, k in enumerate(hk.tolist())}
        ii = np.array([pos.get(k, -1) for k in mk.tolist()])
        p = np.where(ii[:, None] >= 0, h["res"][np.maximum(ii, 0), 0, r], np.nan)
        M.setdefault("fitp", []).append(p)
        M.setdefault("evt", []).append(np.where(ii >= 0, h["evt"][np.maximum(ii, 0)], -1))
        M.setdefault("pt_tp", []).append(np.where(ii >= 0, h["pt"][np.maximum(ii, 0)], np.nan))
    return {k: np.concatenate(v) for k, v in M.items()}, {k: np.concatenate(v) for k, v in S.items()}


def lut_pt(e, p, ev):
    """kf-holistic report.with_lut for one pT error array (parity cross-fitted)"""
    out = np.full(len(e), np.nan)
    ok = np.isfinite(e) & np.isfinite(p).all(1)
    for par in (0, 1):
        tr, te = ok & (ev % 2 == par), ok & (ev % 2 != par)
        out[te] = RP.corrected(e[te], RP.lut(np.where(tr, e, np.nan), p, p[te]), "pt")
    return out


def main():
    M, S = load()
    fp = M["fitp"]
    ev = M["evt"]
    e_fit = 100 * (1 / np.abs(fp[:, 0]) / M["pt"] - 1)
    good = np.isfinite(e_fit) & np.isfinite(M["ct"])
    print("muons", len(e_fit), "with fit and truth", good.sum(), "| max |pT(TP) - pT(SimTrack)| / pT:", np.nanmax(np.abs(M["pt_tp"] / M["pt"] - 1)), flush=True)
    E = dict(fit=e_fit, ct=100 * M["ct"], e_only=100 * (M["e_mid"]), b_only=100 * (3.8112 / M["b_mean"] - 1))
    E["fit - ct"] = 100 * ((1 + e_fit / 100) / (1 + E["ct"] / 100) - 1)
    E["fit - b_only"] = 100 * ((1 + e_fit / 100) / (1 + E["b_only"] / 100) - 1)  # field-map correction along the muon's own OT hits (FPGA: table of B_eff(r, z))
    E["fit - e_only"] = 100 * ((1 + e_fit / 100) / (1 + E["e_only"] / 100) - 1)
    L = {k: lut_pt(np.where(good, v, np.nan), fp, ev) for k, v in E.items()}
    md, js = [], {}
    for reg in ("all", "barrel", "transition", "endcap"):
        md.append(f"\n### {reg}: 1 sigma [% of pT], with the LUT procedure\n\n| quantity | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
        for k in L:
            row = []
            for lo, hi in zip(PT[:-1], PT[1:]):
                m = good & (M["pt"] >= lo) & (M["pt"] < hi) & REG[reg](M["eta"])
                row.append(s68(L[k][m]))
            js[f"{reg}|{k}"] = row
            md.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    # raw medians (bias the LUT removes) of the truth terms, 2-5 GeV
    m = good & (M["pt"] < 5)
    md.append("\nmedians at 2-5 GeV (before the LUT) [% of pT]: " + ", ".join(f"{k} {np.nanmedian(E[k][m]):+.3f}" for k in ("ct", "e_only", "b_only")))
    md.append("p loss vertex -> first OT hit, 2-5 GeV: median %.3f %%, 1 sigma %.3f %%; first -> last OT hit: median %.3f %%, 1 sigma %.3f %%" % (
        100 * np.nanmedian(M["e_first"][m]), 100 * s68(M["e_first"][m]), 100 * np.nanmedian(M["e_span"][m]), 100 * s68(M["e_span"][m])))
    # correlation of the fit error with the truth term
    for lo, hi in ((2, 5), (5, 10), (10, 30)):
        mm = good & (M["pt"] >= lo) & (M["pt"] < hi) & np.isfinite(L["fit"]) & np.isfinite(L["ct"])
        r = np.corrcoef(np.argsort(np.argsort(L["fit"][mm])), np.argsort(np.argsort(L["ct"][mm])))[0, 1]
        md.append(f"rank correlation fit error vs ct, {lo}-{hi} GeV: {r:.3f} ({mm.sum()} muons)")
        js[f"rankcorr|{lo}-{hi}"] = float(r)
    # kinks: realised angle / the fit's Highland width (local p), per class and p bin
    md.append("\n### Realised scattering against the fit's model: 1 sigma of (realised kink / model width), bending plane and dip; Gaussian share beyond 3 = 0.27 %\n")
    md.append("| class | p [GeV] | kinks | bending | dip | share beyond 3 widths (bending) |\n|---|---|---|---|---|---|")
    mo = {k[4:]: v for k, v in S.items() if k.startswith("mod_")}
    pr = {k[4:]: v for k, v in S.items() if k.startswith("pre_")}
    cls = {"PS barrel": (mo["sub"] == 5) & mo["ps"], "2S barrel": (mo["sub"] == 5) & ~mo["ps"], "PS disk": (mo["sub"] == 4) & mo["ps"], "2S disk": (mo["sub"] == 4) & ~mo["ps"]}
    for nm, m in cls.items():
        for lo, hi in ((1.5, 5), (5, 15), (15, 60), (60, 1e9)):
            mm = m & (mo["p"] >= lo) & (mo["p"] < hi)
            ub, ud = mo["kb"][mm] / mo["th"][mm], mo["kd"][mm] / mo["th"][mm]
            r = (s68(ub), s68(ud), 100 * np.mean(np.abs(ub) > 3))
            js[f"kink|{nm}|{lo}-{hi}"] = r
            md.append(f"| {nm} | {lo:g}-{hi:g} | {mm.sum()} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.2f} % |")
    for lo, hi in ((1.5, 5), (5, 15), (15, 60), (60, 1e9)):
        mm = (pr["p"] >= lo) & (pr["p"] < hi)
        ub, ud = pr["kb"][mm] / pr["th"][mm], pr["kd"][mm] / pr["th"][mm]
        r = (s68(ub), s68(ud), 100 * np.mean(np.abs(ub) > 3))
        js[f"kink|pre|{lo}-{hi}"] = r
        md.append(f"| vertex -> first OT (model x/X0 0.08) | {lo:g}-{hi:g} | {mm.sum()} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.2f} % |")
    # per barrel layer, p 2-15 GeV
    md.append("\nper layer, p 1.5-15 GeV: 1 sigma of realised / model (bending, dip)")
    for sub, nm in ((5, "barrel"), (4, "disk")):
        for l in np.unique(mo["lay"][mo["sub"] == sub]):
            mm = (mo["sub"] == sub) & (mo["lay"] == l) & (mo["p"] < 15)
            md.append(f"- {nm} {l}: {s68(mo['kb'][mm] / mo['th'][mm]):.3f}, {s68(mo['kd'][mm] / mo['th'][mm]):.3f} ({mm.sum()} kinks, PS share {mo['ps'][mm].mean():.2f})")
    Path(HERE / "summ.md").write_text("\n".join(md) + "\n")
    Path(HERE / "summ.json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
