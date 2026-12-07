"""verifier: independent recomputation from out/*.npz (no kfr LUT code): counts, 1 sigma, LUT refit, W/T/L, cell ratios"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KR = os.path.dirname(HERE); GF = os.path.dirname(KR)
PAR = ["d0", "z0", "phi", "pt", "eta"]; SET = {t: "test_prompt" if t == "z0" else "test_disp" for t in PAR}
PT = (0, 30, 65, 100, 135, np.inf)
REG = {"all": lambda e: np.ones(len(e), bool), "barrel": lambda e: np.abs(e) < 0.9, "transition": lambda e: (np.abs(e) >= 0.9) & (np.abs(e) < 1.6), "endcap": lambda e: np.abs(e) >= 1.6}
def s68(e):
    e = e[np.isfinite(e)]
    if len(e) < 20: return np.nan
    p = np.percentile(e, [15.87, 84.13]); return (p[1] - p[0]) / 2
J = json.load(open(f"{KR}/kf_reco.json")) if os.path.exists(f"{KR}/kf_reco.json") else None
O = {n: np.load(f"{KR}/out/{n}.npz") for n in ("test_prompt", "test_disp")}
D = {n: np.load(f"{GF}/data/{n}.npz") for n in ("test_prompt", "test_disp", "train_disp")}
res = {}
res["n"] = {n: int(len(D[n]["pt"])) for n in D} | {"out_" + n: {k: int(len(O[n][k])) for k in list(O[n].files)[:3]} for n in O}
mk = D["test_disp"]["mk"]; res["mk_packed"] = bool(np.all(np.diff(mk, axis=1) <= 0))
# LUT refit, independent
T = np.load(f"{KR}/out/train_disp.npz"); res["n_train_out"] = int(len(T["I1_c"]))
res["train_mirror_frac"] = float(D["train_disp"]["mirror"].mean())
def key(c, eta, edges):
    return (c > 0) * 1000 + np.minimum(np.abs(eta) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.abs(c))
L = json.load(open(f"{KR}/out/lut.json"))
rows = ["O5", "O5s", "O4", "O4s", "I1", "I2", "P"]
E = {}; lutdiff = 0.0; zmed = {}
for r in rows:
    tc, te = T[r + "_c"], T[r + "_eta"]
    for i, t in enumerate(PAR):
        y = T[r + "_err"][:, i].astype(np.float64); ok = np.isfinite(y)
        edges = np.quantile(np.abs(tc[ok]), np.arange(1, 8) / 8)
        k = key(tc[ok], te[ok], edges); med = {u: np.median(y[ok][k == u]) for u in np.unique(k)}
        lutdiff = max(lutdiff, max(abs(med[int(u)] - v) for u, v in ((int(a), b) for a, b in L["lut"][r][t]["med"].items())))
        lutdiff = max(lutdiff, float(np.abs(edges - np.array(L["lut"][r][t]["edges"])).max()))
        if t in ("z0", "eta", "pt", "phi", "d0") and r == "I2": zmed[t] = float(np.median(np.abs(list(med.values()))))
        o = O[SET[t]]; e = o[r + "_err"][:, i].astype(np.float64)
        m = np.array([med.get(int(u), 0.0) for u in key(o[r + "_c"], o[r + "_eta"], edges)])
        E[r + "+LUT"] = E.get(r + "+LUT", {}); E[r + "+LUT"][t] = 100 * ((1 + e / 100) / (1 + m / 100) - 1) if t == "pt" else e - m
        if r != "P": E.setdefault(r, {})[t] = e
res["lut_max_absdiff_vs_lutjson"] = lutdiff; res["I2_median_abs_lut_entry"] = zmed
ref = lambda cfg, t, s: np.load(f"{GF}/runs/{cfg}_{t}_16x16_lr0.003_s{s}.npz")["test_e"].astype(np.float64)
E["plain"] = {t: ref("0", t, 1) for t in PAR}
for s in range(1, 6): E[f"nn2_s{s}"] = {t: ref("2", t, s) for t in PAR}
res["ref_len"] = {t: len(E["plain"][t]) for t in PAR}
# 1 sigma all vs json
cmp = {}
for r in E:
    if r.startswith("nn2"): continue
    mine = {t: s68(E[r][t]) for t in PAR}
    js = J["rows"][r]["s68"] if r in J["rows"] else J["refs"][r]["s68"]
    cmp[r] = {t: (round(mine[t], 5), round(js[f"{t}|all|all"], 5)) for t in PAR}
res["s68_all_mine_vs_json"] = cmp
# cells
def cells(t):
    d = D[SET[t]]
    for g in REG:
        for b in range(5):
            yield f"{t}|{g}|{b}", REG[g](d["eta"]) & (d["pt"] >= PT[b]) & (d["pt"] < PT[b + 1])
rat = {}
for r in ("O5", "I2", "I2+LUT"):
    v = [(s68(E[r][t][m]) / s68(E["plain"][t][m]), c) for t in PAR for c, m in cells(t) if m.sum() >= 20]
    rat[r] = dict(max=max(v), min=min(v), n_cells=len(v))
res["ratio_vs_plain_cells"] = rat
res["cells_lt20"] = [c for t in PAR for c, m in cells(t) if m.sum() < 20]
# bootstrap, own rng
rng = np.random.default_rng(12345)
def wtl(A, R):
    c = dict(W=0, T=0, L=0)
    for t in PAR:
        for _, m in cells(t):
            a, b = A[t][m], R[t][m]; ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
            if len(a) < 20: c["T"] += 1; continue
            ix = rng.integers(0, len(a), (2000, len(a)))
            q = lambda x: np.diff(np.percentile(x, [15.87, 84.13], axis=-1), axis=0)[0] / 2
            lo, hi = np.percentile(q(a[ix]) - q(b[ix]), [2.5, 97.5])
            c["W" if hi < 0 else "L" if lo > 0 else "T"] += 1
    return c
W = {}
for r in ("I2+LUT", "O5", "I2", "P+LUT"):
    W[r] = dict(plain=wtl(E[r], E["plain"]), json_plain=J["rows"][r]["wtl"]["plain"]["all"])
W["I2+LUT"]["nn2_mean_mine"] = np.mean([[wtl(E["I2+LUT"], E[f"nn2_s{s}"])[x] for x in "WTL"] for s in range(1, 6)], 0).tolist()
W["I2+LUT"]["nn2_mean_json"] = {x: J["rows"]["I2+LUT"]["wtl"]["nn2_seeds_mean"][x] for x in "WTL"}
W["I2+LUT_vs_P+LUT"] = wtl(E["I2+LUT"], E["P+LUT"])
res["wtl"] = W
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(f"{HERE}/v1.json", "w"), indent=1, default=float)
