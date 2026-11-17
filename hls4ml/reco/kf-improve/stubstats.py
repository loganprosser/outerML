import pickle, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE.parent / "kf-holistic" / "modtab.pkl", "rb"))
out = {}
for c, nm in ((0, "beam"), (1, "free")):
    n, d2, tot, tl, ps = [], 0, 0, 0, 0
    for s in "AB":
        for j in pickle.load(open(G17 / f"jobs_{s}.pkl", "rb")):
            if c not in j["off"]: continue
            st = j["off"][c]["stubs"]; n.append(len(st))
            for d in st:
                t = T[d["detId"]]; tot += 1
                d2 += (not t["barrel"]) and (not t["ps"]); tl += t["barrel"] and abs(t["n"][2]) > 0.02; ps += t["ps"]
    out[nm] = dict(tracks=len(n), mean_stubs=float(np.mean(n)), max_stubs=int(max(n)), frac_2S_disk=d2 / tot, frac_tilted=tl / tot, frac_PS=ps / tot, dist={int(k): int((np.array(n) == k).sum()) for k in np.unique(n)})
print(json.dumps(out, indent=1)); json.dump(out, open(HERE / "stubstats.json", "w"), indent=1)
