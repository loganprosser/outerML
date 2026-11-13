"""verify-nn step 4 (own code): low-pT group significance, z0/eta against the better of fit / fit + LUT, beam-line z0 baseline, nets vs Cramer-Rao."""
import numpy as np, json
R = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/"
s68 = lambda x: 0.5 * (np.percentile(x, 84.13) - np.percentile(x, 15.87))
TE = np.load(R + "reco-nn/test_errors.npz")
r = np.load(R + "reco-nn/runs/16x16.npz"); nets = json.loads(str(r["nets"])); best = r["best"]
D = {s: np.load(R + f"reco-nn/ds/{s}.npz") for s in ("test_disp", "test_prompt")}
rng = np.random.default_rng(3)
def seeds(t, st, s, i):
    ks = [k for k, n in enumerate(nets) if n[1] == t and n[2] == st]
    lr = min({nets[k][0] for k in ks}, key=lambda l: np.mean([best[k] for k in ks if nets[k][0] == l]))
    e = D[s]["e"][:, i]
    return [100 * ((1 + e / 100) / (1 + r[f"mu_{s}"][k] / 100) - 1) if t == "pt" else e - r[f"mu_{s}"][k] for k in ks if nets[k][0] == lr]
low = D["test_disp"]["pt"] < 30
for t, i in (("d0", 0), ("phi", 2)):
    E = seeds(t, "fit", "test_disp", i); b = TE[f"fit_lut|{t}"]
    idx = np.flatnonzero(low)
    rat = [np.mean([s68(x[j]) for x in E]) / s68(b[j]) for j in (rng.choice(idx, len(idx)) for _ in range(300))]
    print(f"16x16 fit-only {t} pT 0-30: ratio {np.mean([s68(x[low]) for x in E]) / s68(b[low]):.3f} paired bootstrap sd {np.std(rat):.3f}")
for t, i, s in (("z0", 1, "test_prompt"), ("eta", 4, "test_disp")):
    nl, lu = s68(D[s]["e"][:, i]), s68(TE[f"fit_lut|{t}"])
    for st in ("fit", "fit+feat", "all"):
        v = np.mean([s68(x) for x in seeds(t, st, s, i)])
        print(f"{t} 16x16 {st}: {v:.4g}  / fit+LUT {v/lu:.3f}  / fit no LUT {v/nl:.3f}")
EC = np.load(R + "reco-hitmodel/fits_hm/errors_cls+fpga.npz")
print("z0 prompt beam-if-fits + LUT (class errors):", s68(EC["test_prompt|R2 chosen, beam if it fits + LUT|z0"]))
CR = json.load(open(R + "reco-hitmodel/crlb_summary.json"))["cls+fpga"]["ms"]
for t, v in (("d0", 92.42), ("d0", 91.97), ("phi", 0.4166), ("pt", 2.240)):
    print(f"net {t} {v} / CR {CR[t]['all']:.4g} = {v / CR[t]['all']:.3f}")
for t in ("d0", "z0", "phi", "pt", "eta"):
    print(f"fit+LUT / CR {t}: {s68(TE[f'fit_lut|{t}']) / CR[t]['all']:.3f}")
