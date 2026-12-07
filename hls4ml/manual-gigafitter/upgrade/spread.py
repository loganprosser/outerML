"""W/T/L of each row vs U0 and vs U0 + NN2 under 3 bootstrap random streams (original, salt a, salt b) -> spread.json. Run locally."""
import json, numpy as np
F = ["results_upgrade.json", "results_upgrade_saltA.json", "results_upgrade_saltB.json"]
Rs = [json.load(open(f)) for f in F]
out = {}
for k in Rs[0]["wtl"]:
    v = np.array([[np.mean([w["all"][c] for w in R["wtl"][k].values()]) for c in "WTL"] for R in Rs])
    out[k] = dict(per_stream=v.tolist(), mean=v.mean(0).tolist(), max_range=float(np.ptp(v, axis=0).max()))
json.dump(out, open("spread.json", "w"), indent=1)
for k, d in out.items():
    print(f"{k:35s} " + " | ".join("/".join(f"{x:.1f}" for x in r) for r in d["per_stream"]) + f"  range {d['max_range']:.1f}")
print("max range single-fit rows (not 5-seed means):", max(d["max_range"] for k, d in out.items() if k.split("|")[0] in ("U1","U2","U3","U2L","U4","U4b","R2","R2 + LUT","R2 chosen + LUT")))
