"""verify-nn step 2 (own code): recompute net 1 sigma from runs/*.npz per-seed predictions, groups, bootstrap, fixed point, baselines."""
import numpy as np, json
R = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/"
T5 = ("d0", "z0", "phi", "pt", "eta")
SMP = dict(d0="test_disp", z0="test_prompt", phi="test_disp", pt="test_disp", eta="test_disp")
s68 = lambda x: 0.5 * (np.percentile(x, 84.13) - np.percentile(x, 15.87))
TE = np.load(R + "reco-nn/test_errors.npz")
RES = json.load(open(R + "reco-nn/results.json"))
DS = {s: np.load(R + f"reco-nn/ds/{s}.npz") for s in ("test_disp", "test_prompt")}
def groups(s):
    pt, ae = DS[s]["pt"], np.abs(DS[s]["eta"])
    return {"all": np.ones(len(pt), bool), "barrel": ae < 0.9, "pT 0-30": pt < 30, "pT 30-65": (pt >= 30) & (pt < 65), "pT 65-100": (pt >= 65) & (pt < 100),
            "pT 100-135": (pt >= 100) & (pt < 135), "pT 135-inf": pt >= 135}
G = {s: groups(s) for s in DS}
print("counts", {k: int(m.sum()) for k, m in G["test_disp"].items()})
corr = lambda e, mu, t: 100 * ((1 + e / 100) / (1 + mu / 100) - 1) if t == "pt" else e - mu
base = {t: TE[f"fit_lut|{t}"].astype(np.float64) for t in T5}
fitn = {t: DS[SMP[t]]["e"][:, i] for i, t in enumerate(T5)}
sc = lambda e, t: {g: s68(e[m]) for g, m in G[SMP[t]].items()}
B0 = {t: sc(base[t], t) for t in T5}
print("fit+LUT", {t: round(B0[t]["all"], 4) for t in T5})
print("fit no LUT", {t: round(s68(fitn[t]), 4) for t in T5})
print("stated+LUT", {t: round(s68(TE[f'stated_lut|{t}']), 4) for t in T5})
rng = np.random.default_rng(7)
BOOT = [rng.integers(0, 12126, 12126) for _ in range(300)]
out = {}
for size in ("8x8", "16x16", "32x32", "256x128"):
    r = np.load(R + f"reco-nn/runs/{size}.npz")
    nets = json.loads(str(r["nets"])); best = r["best"]
    for st in ("fit", "fit+sum", "fit+res", "fit+feat", "all"):
        for i, t in enumerate(T5):
            ks = [k for k, n in enumerate(nets) if n[1] == t and n[2] == st]
            lrs = sorted({nets[k][0] for k in ks})
            lr = min(lrs, key=lambda l: np.mean([best[k] for k in ks if nets[k][0] == l]))
            sel = [k for k in ks if nets[k][0] == lr]
            s = SMP[t]; e = fitn[t]
            per = [corr(e, r[f"mu_{s}"][k].astype(np.float64), t) for k in sel]
            mean3 = {g: np.mean([s68(x[m]) for x in per]) for g, m in G[s].items()}
            ens = corr(e, np.mean([r[f"mu_{s}"][k].astype(np.float64) for k in sel], 0), t)
            claimed = RES["nets"][size][st][t]["mean3"]
            dmax = max(abs(mean3[g] / claimed[g] - 1) for g in mean3)
            ensd = np.abs(ens - TE[f"{size}|{st}|{t}"]).max()
            ratio = {g: mean3[g] / B0[t][g] for g in mean3}
            # paired bootstrap of the ratio (ensemble of the per-seed errors would differ; use seed 0 net vs base)
            bs = [s68(per[0][b]) / s68(base[t][b]) for b in BOOT[:200]] if size == "16x16" and st in ("fit", "all") else None
            out[(size, st, t)] = dict(mean3=mean3, ratio=ratio, lr=lr, hold=float(np.mean([best[k] for k in sel])), dmax=dmax, ensd=ensd, bsd=np.std(bs) if bs else None,
                                      fx=(s68(TE[f"{size}|{st}|{t}|fixed"]) / s68(ens) - 1) if f"{size}|{st}|{t}|fixed" in TE else None)
for (size, st, t), v in out.items():
    if st == "fit+sum" and size != "16x16":
        continue
    print(f"{size:7s} {st:8s} {t:4s} lr {v['lr']:.0e} hold {v['hold']:.4f} all {v['mean3']['all']:.4g} ({v['ratio']['all']:.3f}) barrel {v['ratio']['barrel']:.3f} "
          f"pT0-30 {v['ratio']['pT 0-30']:.3f} 30-65 {v['ratio']['pT 30-65']:.3f} 65-100 {v['ratio']['pT 65-100']:.3f} 100-135 {v['ratio']['pT 100-135']:.3f} >=135 {v['ratio']['pT 135-inf']:.3f}"
          f" | rel diff vs claimed {v['dmax']:.1e} ens diff {v['ensd']:.1e}" + (f" bs sd {v['bsd']:.4f}" if v['bsd'] else "") + (f" fx/float-1 {v['fx']:+.4f}" if v['fx'] is not None else ""))
