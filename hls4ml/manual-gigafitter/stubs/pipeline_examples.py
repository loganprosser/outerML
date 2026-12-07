"""pipeline.tex: one muon through each path (L1 stubs, offline reco hits), and what the error ellipse fed to the gigafitter does.
cluster: bash run.sh pipeline_examples.py  -> ../pipeline.json, ../pl_{l1_hits,l1_steps,reco_hits,reco_steps,err}.tex
(1) L1: one gun17 muon (4-parameter fit with the beam line) from the official-stub dump: its stubs (Lorentz-shifted position, error ellipse), FastFit seed, the fit after
    Gauss-Newton step 1 and 2, the gigafitter + LUT, the official and firmware Kalman filters on the same muon (evaluate_stubs.prepare), truth.
    Chosen: barrel, 6 stubs, true pT 40-60 GeV, the muon whose |pT error| (gigafit + Lorentz) is closest to the median of those.
(2) Offline: one reco-hit test track of Paper I's sample (../data/test_prompt.npz), chosen the same way; its hits, seed, steps, truth.
(3) Error variants on every stub-dump muon (g17_0 = 4-parameter fit for pT, z0, phi, eta; g17_1 = 5-parameter fit for d0): the 2-step fit with the error ellipse changed.
    Variant 0 must reproduce the stored fit rows_g17_*_lor.npz (asserted)."""
import json

import numpy as np
import torch

import gf as G

ERR_RECO = G.errors  # reco-hit error convention, before gfs replaces it with the stub one
import evaluate_stubs as ES  # noqa: E402
import gfs as S  # noqa: E402

ROOT = ES.HERE.parent
f64 = torch.float64
S.set_ns(S.ns_all())
COLS = dict(d0=0, z0=1, phi=2, pt=3, eta=4)  # gfs.errors / gf.errors column order


def s68(x):
    x = x[np.isfinite(x)]
    return float((np.percentile(x, 84.13447) - np.percentile(x, 15.86553)) / 2) if len(x) >= 20 else float("nan")


def fit_steps(b, beam):
    """FastFit seed and the perigee after each Gauss-Newton step"""
    S.set_beam(beam)
    p, s = G.seed(b["h"], b["mk"])
    W = G.wmat(b["U"], b["lam"])
    out = [p]
    for _ in range(G.N_GN):
        p, s = G.gn(p, s, b["h"], W, b["mk"], None)
        out.append(p)
    return out


def hits_table(h, U, lam, mk, rot=0.0, shift=None):
    rows = []
    for k in range(int(mk.sum())):
        x, y, z = h[k]
        sa, sl = 1e4 * np.sqrt(lam[k][1]), np.sqrt(lam[k][2])
        rows.append(dict(r_cm=float(np.hypot(x, y)), phi_rad=float(np.arctan2(y, x) + rot), z_cm=float(z), part="barrel" if abs(z) < 120 else "disk",  # as gf.prep
                         module="PS" if sl < 0.1 else "2S", sig_across_um=float(sa), sig_along_cm=float(sl),
                         lorentz_um=None if shift is None else float(1e4 * np.linalg.norm(shift[k]))))
    return rows


def pick(cand, err):
    """index (into cand) of the track whose |err| is closest to the median |err| of the candidates"""
    a = np.abs(err)
    return int(np.argmin(np.abs(a - np.median(a))))


def l1_example():
    ctx = ES.prepare("g17", "beam")
    D, E, common, idx = ctx["D"], ctx["E"], ctx["common"], ctx["idx"]
    Dm = np.load(ES.DATA / "g17_0.npz")
    nst = np.where(idx >= 0, Dm["mk"].sum(1)[np.maximum(idx, 0)], 0)
    cand = np.where(common & (np.abs(D["eta"]) < 0.9) & (nst == 6) & (D["pt"] > 40) & (D["pt"] < 60))[0]
    i = int(cand[pick(cand, E["gigafit + Lorentz"]["pt"][cand])])
    j = int(idx[i])
    b = {k: torch.tensor(Dm[kk][j:j + 1], dtype=f64) for k, kk in (("h", "hl"), ("mk", "mk"), ("U", "U"), ("lam", "lam"), ("radl", "radl"))}
    for k, kk in (("d0h", "d0h"), ("z0h", "z0h"), ("phi_t", "phi"), ("pt", "pt"), ("eta_t", "eta")):
        b[k] = torch.tensor(Dm[kk][j:j + 1], dtype=f64)
    ps = fit_steps(b, beam=True)
    names = ["FastFit seed", "after Gauss-Newton step 1", "after Gauss-Newton step 2"]
    steps = {nm: S.errors(p, b)[0].numpy().tolist() for nm, p in zip(names, ps)}
    stored = E["gigafit + Lorentz"]
    chk = max(abs(steps[names[2]][COLS[t]] - stored[t][i]) for t in ("z0", "phi", "pt", "eta"))
    assert chk < 1e-6, chk
    other = {nm: [float(E[r][t][i]) if t != "d0" else float("nan") for t in ("d0", "z0", "phi", "pt", "eta")]
             for nm, r in (("gigafitter + LUT (final)", "gigafit + Lorentz + LUT"), ("official Kalman filter (CMSSW default)", "official KF"), ("firmware Kalman filter", "firmware KF"))}
    truth = dict(pt=float(D["pt"][i]), phi=float(D["phi"][i]), eta=float(D["eta"][i]), z0_mm=float(10 * D["z0h"][i]))
    hits = hits_table(Dm["hl"][j], Dm["U"][j], Dm["lam"][j], Dm["mk"][j], shift=Dm["hl"][j] - Dm["hr"][j])
    return dict(evt=int(Dm["evt"][j]), truth=truth, hits=hits, errors=steps | other, n_candidates=int(len(cand)), step2_vs_stored_max_abs=float(chk))


def reco_example():
    b, meta = G.load(ROOT / "data" / "test_prompt.npz", "cpu")
    mk = b["mk"].numpy()
    eta, pt = meta["eta"], meta["pt"]
    with torch.no_grad():
        S.set_beam(False)
        p2 = fit_steps(b, beam=False)[-1]
        e2 = ERR_RECO(p2, b).numpy()
    cand = np.where((np.abs(eta) < 0.9) & (mk.sum(1) == 6) & (pt > 40) & (pt < 60) & np.isfinite(e2).all(1))[0]
    i = int(cand[pick(cand, e2[cand, COLS["pt"]])])
    b1 = {k: v[i:i + 1] for k, v in b.items()}
    ps = fit_steps(b1, beam=False)
    names = ["FastFit seed", "after Gauss-Newton step 1", "after Gauss-Newton step 2"]
    steps = {nm: ERR_RECO(p, b1)[0].numpy().tolist() for nm, p in zip(names, ps)}
    rot = float(b1["rot"][0])
    truth = dict(pt=float(pt[i]), phi=float(b1["phi_t"][0]), eta=float(b1["eta_t"][0]), z0_mm=float(10 * b1["z0"][0]))
    hits = hits_table(b1["h"][0].numpy(), b1["U"][0].numpy(), b1["lam"][0].numpy(), mk[i], rot=rot)
    return dict(index=i, truth=truth, hits=hits, errors=steps, n_candidates=int(len(cand)))


VARIANTS = [
    ("as fed: pitch/$\\sqrt{12}$ across, length/$\\sqrt{12}$ along", lambda l: l),
    ("every error $\\times 2$", lambda l: 4 * l),
    ("along-strip error = across (strip read as a point)", lambda l: torch.stack([l[..., 0], l[..., 1], l[..., 1]], -1)),
    ("along-strip error 1\\,m (direction ignored)", lambda l: torch.stack([l[..., 0], l[..., 1], torch.full_like(l[..., 2], 1e4)], -1)),
    ("1\\,cm in every direction (unweighted)", lambda l: torch.ones_like(l)),
]


def error_variants():
    out = {}
    for name, beam, pars in (("g17_0", True, ("pt", "z0", "phi", "eta")), ("g17_1", False, ("d0",))):
        b, meta = S.load(name, "hl")
        ptt = meta["pt"]
        bins = {"2-5": (ptt >= 2) & (ptt < 5), ">=135": ptt >= 135}
        stored = np.load(ES.DATA / f"rows_{name}_lor.npz")
        for k, (vn, f) in enumerate(VARIANTS):
            bb = dict(b)
            bb["lam"] = f(b["lam"])
            r = S.run_fit(bb, beam)
            if k == 0:
                key = "e" if "e" in stored.files else "par"
                d = np.nanmax(np.abs(r[key] - stored[key]))
                out[f"check_{name}"] = float(d)
                assert d < 1e-6, (name, d)
            for t in pars:
                for bn, m in bins.items():
                    out.setdefault(vn, {})[f"{t}|{bn}"] = s68(r["e"][m, COLS[t]])
            print(name, vn, {kk: round(v, 4) for kk, v in out[vn].items()}, flush=True)
    return out


def f3(v):
    return "--" if v is None or not np.isfinite(v) else (f"{v:#.3g}".rstrip(".") if abs(v) < 1000 else f"{v:,.0f}")


def write(res):
    L = []
    for h in res["l1"]["hits"]:
        L.append(f"{h['part']} & {h['module']} & {h['r_cm']:.1f} & {h['phi_rad']:.4f} & {h['z_cm']:.2f} & {h['sig_across_um']:.1f} & "
                 f"{h['sig_along_cm'] * 10:.2f} & {h['lorentz_um']:.1f} \\\\")
    (ROOT / "pl_l1_hits.tex").write_text("\n".join(L) + "\n")
    L = []
    for h in res["reco"]["hits"]:
        L.append(f"{h['part']} & {h['module']} & {h['r_cm']:.1f} & {h['phi_rad']:.4f} & {h['z_cm']:.2f} & {h['sig_across_um']:.1f} & {h['sig_along_cm'] * 10:.2f} \\\\")
    (ROOT / "pl_reco_hits.tex").write_text("\n".join(L) + "\n")

    def steps_tex(ex, rows):
        t = ex["truth"]
        out = []
        lab = {"FastFit seed": "seed (FastFit)", "after Gauss-Newton step 1": "Gauss--Newton step 1", "after Gauss-Newton step 2": "Gauss--Newton step 2",
               "gigafitter + LUT (final)": "+ LUT (final gigafitter)", "official Kalman filter (CMSSW default)": "official KF (CMSSW default)", "firmware Kalman filter": "firmware KF"}
        for nm in rows:
            e = ex["errors"][nm]
            pt = t["pt"] * (1 + e[COLS["pt"]] / 100)
            out.append(f"{lab[nm]} & {pt:.2f} & {e[COLS['pt']]:+.2f} & {t['phi'] + e[COLS['phi']] / 1e3:.5f} & {e[COLS['phi']]:+.3f} & {t['eta'] + e[COLS['eta']] / 1e4:.4f} & "
                       f"{e[COLS['eta']]:+.1f} & {t['z0_mm'] + e[COLS['z0']]:.2f} & {e[COLS['z0']]:+.2f} \\\\")
        out.append(r"\midrule" + "\n" + f"truth & {t['pt']:.2f} & & {t['phi']:.5f} & & {t['eta']:.4f} & & {t['z0_mm']:.2f} & \\\\")
        return "\n".join(out) + "\n"

    (ROOT / "pl_l1_steps.tex").write_text(steps_tex(res["l1"], ["FastFit seed", "after Gauss-Newton step 1", "after Gauss-Newton step 2", "gigafitter + LUT (final)",
                                                                "official Kalman filter (CMSSW default)", "firmware Kalman filter"]))
    (ROOT / "pl_reco_steps.tex").write_text(steps_tex(res["reco"], ["FastFit seed", "after Gauss-Newton step 1", "after Gauss-Newton step 2"]))
    L = []
    for vn, _ in VARIANTS:
        v = res["variants"][vn]
        L.append(f"{vn} & " + " & ".join(f3(v[f"{t}|{bn}"]) for t in ("pt", "d0", "z0", "phi", "eta") for bn in ("2-5", ">=135")) + r" \\")
    (ROOT / "pl_err.tex").write_text("\n".join(L) + "\n")


def main():
    res = dict(l1=l1_example(), reco=reco_example(), variants=error_variants())
    (ROOT / "pipeline.json").write_text(json.dumps(res, indent=1, default=float))
    write(res)
    print("checks:", res["l1"]["step2_vs_stored_max_abs"], {k: v for k, v in res["variants"].items() if k.startswith("check")}, flush=True)


if __name__ == "__main__":
    main()
