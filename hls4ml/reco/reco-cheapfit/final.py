"""Merge res_ab/res_c/res_d.json -> results.json (table, frontier, paired bootstrap of the frontier variants against the baseline)."""
import json
import numpy as np
import cost as CO

T = ("d0", "z0", "phi", "pt", "eta")
BASE = "base: 2 steps + removal (rebuild) + 1 step"
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)
R, ERR = {}, {}
for tag in ("ab", "c", "d"):
    r = json.load(open(f"res_{tag}.json"))
    z = np.load(f"errs_{tag}.npz")
    for n, v in r.items():
        R[n] = dict(group=tag, mults=v["mults"], dsp=CO.dsp(v["mults"]), sigma={t: v["sigma"][t]["lut"] for t in T}, raw={t: v["sigma"][t]["raw"] for t in T},
                    failed=v["failed"], entries=v.get("entries"))
        ERR[n] = {t: z[f"{n}|{t}"] for t in T}
b = R[BASE]["sigma"]
for n, v in R.items():
    v["ratio"] = {t: v["sigma"][t] / b[t] for t in T}
    v["worst"] = max(v["ratio"].values())
frontier = {}
for tol in (0.01, 0.03):
    ok = [n for n, v in R.items() if v["worst"] <= 1 + tol]
    frontier[f"{int(tol*100)}%"] = sorted(ok, key=lambda n: R[n]["dsp"])[:3]
rng = np.random.default_rng(0)
N = len(ERR[BASE]["d0"])
idx = rng.integers(0, N, (1000, N))
def boot(n):
    out = {}
    for t in T:
        a, c = ERR[n][t], ERR[BASE][t]
        ok = np.isfinite(a) & np.isfinite(c)
        rr = np.array([s68(a[i[ok[i]]]) / s68(c[i[ok[i]]]) for i in idx])
        out[t] = dict(ratio=float(np.median(rr)), lo=float(np.percentile(rr, 16)), hi=float(np.percentile(rr, 84)))
    return out
want = set(sum(frontier.values(), [])) | {n for n in R if n.startswith(("b", "a1", "a2", "c2 stub modules", "c1 ideal modules", "c2 stub, 3")) or n in ("d stub, K+scattering, 2 pass, removal (K^-j tables)",)}
for n in sorted(want):
    R[n]["bootstrap"] = boot(n)
R["_frontier"], R["_old_rough_dsp_base"] = frontier, CO.dsp(CO.old_rough(12, 3))
json.dump(R, open("results.json", "w"), indent=1)
print(f"{'variant':62s} {'mults':>6s} {'DSP':>4s}  " + "  ".join(f"{t:>14s}" for t in T))
for n, v in sorted((x for x in R.items() if not x[0].startswith("_") and not x[0].startswith("scan")), key=lambda x: x[1]["dsp"]):
    print(f"{n:62s} {v['mults']:6d} {v['dsp']:4d}  " + "  ".join(f"{v['sigma'][t]:8.4g}({v['ratio'][t]:.3f})" for t in T))
print(frontier)
for n in sorted(want):
    print(n, {t: f"{x['ratio']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]" for t, x in R[n]["bootstrap"].items()})
