import json, numpy as np
a, b = (json.load(open(f"ranges_{m}_prior.json")) for m in ("trainb", "trainf"))
out = {k: (np.maximum(np.array(a[k]), np.array(b[k])) if k in a and k in b else np.array(a.get(k, b.get(k)))).tolist() for k in set(a) | set(b)}
json.dump(out, open("ranges_prior.json", "w"))
print(len(out), "classes")
