"""cavity-variance table from the diag run (non-holdout training muons, exact leave-one-out cavity c = p/(1-p), whitened along units): median c per
level: hit-pattern|pT bin|position, hit-pattern|position, class|pT bin, class  -> cavtab.json; lookup falls back through the levels (bflib.fit_all)"""
import pickle, json, sys, numpy as np
from collections import defaultdict
d = pickle.load(open(sys.argv[1], "rb"))
minn = int(sys.argv[2]) if len(sys.argv) > 2 else 20
OUTF = sys.argv[3] if len(sys.argv) > 3 else "cavtab_0.json"
acc = defaultdict(list)
for cl, ptb, p, c, *_ in d:
    pat = ",".join(cl)
    for i, (k, ci) in enumerate(zip(cl, c)):
        for key in (f"{pat}|{ptb}|{i}", f"{pat}|{i}", k + "|" + ptb, k):
            acc[key].append(ci)
tab = {k: float(np.median(v)) for k, v in acc.items() if len(v) >= minn}
json.dump(tab, open(OUTF, "w"), sort_keys=True)
print("tracks", len(d), "table entries", len(tab), "of which pattern|pT|pos", sum(k.count("|") == 2 for k in tab))
# scatter of log c around the table value, per level used
for lev, f in (("pattern|pT|pos", lambda cl, ptb, i, k: f"{','.join(cl)}|{ptb}|{i}"), ("class|pT", lambda cl, ptb, i, k: k + "|" + ptb), ("class", lambda cl, ptb, i, k: k)):
    r = []
    for cl, ptb, p, c, *_ in d:
        for i, (k, ci) in enumerate(zip(cl, c)):
            key = f(cl, ptb, i, k)
            if key in tab:
                r.append(np.log(ci / tab[key]))
    r = np.array(r); print(f"{lev:16s} n={len(r)}  rms of ln(c/table) {np.sqrt((r**2).mean()):.3f}  16-84% half-width {(np.percentile(r,84)-np.percentile(r,16))/2:.3f}")
