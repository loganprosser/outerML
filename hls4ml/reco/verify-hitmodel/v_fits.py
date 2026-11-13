"""Independent recompute of the hit-model headline numbers from fits_hm/*.npz (params, cols 0:5) and fpga-config/data_reco truth.
Own error definitions (params - truth), own LUT, own groups. No import of reco-hitmodel or reco-improve code."""
import json, sys
import numpy as np
B = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml"
HM, DR = f"{B}/reco/reco-hitmodel/fits_hm", f"{B}/fpga-config/data_reco"
T5 = ("d0", "z0", "phi", "pt", "eta")
s68 = lambda e: float((np.percentile(e, 84.13) - np.percentile(e, 15.87)) / 2)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

def errs(p, d, ophi):  # params are in the global frame; phi: canonical frame = FastFit phi X[:,2] + fit offset (urad, col 7)
    return dict(d0=1e4 * (p[:, 3] - d["d0"]), z0=1e4 * (p[:, 4] - d["z0"]), phi=1e3 * wrap(d["X2"] + 1e-6 * ophi - d["phi_t"]),
                pt=100 * (np.abs(d["c_t"] / p[:, 0]) - 1), eta=1e4 * (p[:, 1] - d["eta_t"]))

def lutkey(p, edges):
    return (p[:, 0] > 0) * 1000 + np.minimum(np.abs(p[:, 1]) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.abs(p[:, 0]))

def lut_apply(e_te, p_te, e_tr, p_tr, t):
    edges = np.quantile(np.abs(p_tr[:, 0]), np.arange(1, 8) / 8)
    ktr, kte = lutkey(p_tr, edges), lutkey(p_te, edges)
    med = {u: np.median(e_tr[ktr == u]) for u in np.unique(ktr)}
    m = np.array([med.get(u, 0.0) for u in kte])
    return 100 * ((1 + e_te / 100) / (1 + m / 100) - 1) if t == "pt" else e_te - m

def groups(d):
    g = {"all": np.ones(len(d["pt"]), bool), "barrel": d["eta"] < 0.9}
    for lo, hi in ((0, 30), (30, 65), (65, 100), (100, 135), (135, np.inf)):
        g[f"pT {lo}-{hi}"] = (d["pt"] >= lo) & (d["pt"] < hi)
    return g

D = {k: dict(np.load(f"{DR}/{k}.npz")) for k in ("test_disp", "test_prompt")}
for d in D.values(): d["X2"] = d["X"][:, 2]
R = np.load(f"{B}/reco/best_vs_sim_reco.npz")
for k, d in D.items():
    for c in ("pt", "eta", "c_t", "d0", "z0"):
        assert np.array_equal(R[f"{k}|truth|{c}"].astype(d[c].dtype), d[c]) or np.allclose(R[f"{k}|truth|{c}"], d[c], rtol=0, atol=1e-12), (k, c)
print("truth in data_reco == best_vs_sim_reco truth, both test sets, 12126 rows each:", len(D["test_disp"]["pt"]), len(D["test_prompt"]["pt"]))
dp, dd = D["test_prompt"], D["test_disp"]
print("disp vs prompt copies: same pt/eta/c_t", np.array_equal(dp["pt"], dd["pt"]), np.array_equal(dp["c_t"], dd["c_t"]),
      "| d0 prompt range", float(np.abs(dp["d0"]).max()), "disp |d0| max", float(np.abs(dd["d0"]).max()))
tr_all = np.load(f"{DR}/train_disp.npz")
TR = {c: tr_all[c] for c in ("d0", "z0", "phi_t", "c_t", "eta_t", "pt", "eta")}
TR["X2"] = tr_all["X"][:, 2]
n_tr = len(TR["d0"])
res = {}
PER = {}
for model in ("stated", "cls", "cls+fpga"):
    ftr = np.load(f"{HM}/{model}_train_disp.npz")
    rows = ftr["rows"]
    dtr = {c: v[rows] for c, v in TR.items()}
    mir = (rows // (n_tr // 32)) % 2 == 1
    res[model] = {}
    for k, d in D.items():
        f = np.load(f"{HM}/{model}_{k}.npz")
        V = list(f["variants"])
        assert np.array_equal(f["rows"], np.arange(len(d["pt"]))), "row order"
        out = f["out"]
        nfail = {v: int(np.isnan(out[:, i, :5]).any(1).sum()) for i, v in enumerate(V)}
        r, b = V.index("R2 chosen"), V.index("R2 chosen + beam")
        use = out[:, b, 17] < 9.0
        P = {"R2 chosen": out[:, r, :8], "beam if fits": np.where(use[:, None], out[:, b, :8], out[:, r, :8])}
        Ptr = {"R2 chosen": ftr["out"][:, r, :8], "beam if fits": np.where((ftr["out"][:, b, 17] < 9.0)[:, None], ftr["out"][:, b, :8], ftr["out"][:, r, :8])}
        g = groups(d)
        res[model][k] = {"failed": nfail, "beam_used": float(use.mean())}
        for vn in P:
            E, Etr = errs(P[vn], d, P[vn][:, 7]), errs(Ptr[vn], dtr, Ptr[vn][:, 7])

            for t in T5:
                sel = ~mir if t == "z0" else np.ones(len(rows), bool)
                eL = lut_apply(E[t], P[vn], Etr[t][sel], Ptr[vn][sel], t)
                assert np.isfinite(eL).all()
                res[model][k][f"{vn}|{t}|raw"] = {gn: s68(E[t][m]) for gn, m in g.items()}
                res[model][k][f"{vn}|{t}|LUT"] = {gn: s68(eL[m]) for gn, m in g.items()}
                PER[(model, k, vn, t)] = eL
                if model == "stated" and vn == "R2 chosen":
                    ref = R[f"{k}|R2 chosen|{t}"].astype(float)
                    res[model][k][f"maxdiff_vs_bvs_raw|{t}"] = float(np.abs(E[t] - ref).max())
        # their per-track errors file vs mine
        Eth = np.load(f"{HM}/errors_{model}.npz")
        for t in T5:
            res[model][k][f"their_LUT_s68|{t}"] = s68(Eth[f"{k}|R2 chosen + LUT|{t}"].astype(float))
for model in res:
    for k in res[model]:
        r_ = res[model][k]
        print(model, k, "failed", r_["failed"], "beam used %.3f" % r_["beam_used"])
        for t in T5:
            s = "disp" if k == "test_disp" else "prompt"
            print(f"  {t:3s} R2c+LUT mine " + " ".join(f"{gn}:{v:.4g}" for gn, v in r_[f"R2 chosen|{t}|LUT"].items()),
                  f"| theirs all {r_[f'their_LUT_s68|{t}']:.4g}", f"| beam+LUT all {r_[f'beam if fits|{t}|LUT']['all']:.4g}",
                  (f"| raw vs bvs maxdiff {r_.get(f'maxdiff_vs_bvs_raw|{t}', float('nan')):.3g}" if model == "stated" else ""))

# paired bootstrap of the FPGA-view / stated ratio (same tracks), and comparison with the documented baseline (best_vs_sim_reco, 200k-row LUT)
rng = np.random.default_rng(1)
idx = rng.integers(0, 12126, (300, 12126))
print("\nratio cls+fpga / stated (R2 chosen + LUT; z0 on prompt), paired bootstrap 68% interval; and vs best_vs_sim_reco R2 chosen + LUT")
cmp = {}
for t in T5:
    k = "test_prompt" if t == "z0" else "test_disp"
    a, b = PER[("cls+fpga", k, "R2 chosen", t)], PER[("stated", k, "R2 chosen", t)]
    ref = R[f"{k}|R2 chosen + LUT|{t}"].astype(float)
    rb = np.array([s68(a[i]) / s68(b[i]) for i in idx])
    cmp[t] = dict(ratio=s68(a) / s68(b), boot16=float(np.percentile(rb, 15.87)), boot84=float(np.percentile(rb, 84.13)), bvs_baseline=s68(ref), ratio_vs_bvs=s68(a) / s68(ref))
    print(t, {q: round(v, 4) for q, v in cmp[t].items()})
for t in T5:
    a, ref = PER[("cls+fpga", "test_prompt", "beam if fits", t)], R[f"test_prompt|R2 chosen, beam if it fits + LUT|{t}"].astype(float)
    print("prompt beam-if-fits + LUT", t, "fpga view %.4g, stated %.4g, bvs %.4g" % (s68(a), s68(PER[("stated", "test_prompt", "beam if fits", t)]), s68(ref)))
json.dump(dict(res=res, cmp=cmp), open("v_fits.json", "w"), indent=1)
print("\nprompt beam-if-fits + LUT, ratio cls+fpga / stated with paired bootstrap 68% interval")
for t in T5:
    a, b = PER[("cls+fpga", "test_prompt", "beam if fits", t)], PER[("stated", "test_prompt", "beam if fits", t)]
    rb = np.array([s68(a[i]) / s68(b[i]) for i in idx])
    print(t, round(s68(a) / s68(b), 4), np.round(np.percentile(rb, [15.87, 84.13]), 4))
import glob
for p in sorted(glob.glob(f"{HM}/*_train_disp.npz")) + sorted(glob.glob(f"{HM}/*_hold_disp.npz")):
    o = np.load(p)["out"]
    print(p.split("/")[-1], o.shape[0], "failed per variant", np.isnan(o[:, :, :5]).any(2).sum(0))
