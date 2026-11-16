import json, sys, time
from multiprocessing import Pool
import numpy as np
import runner as R
import variants_ab as V


def one(name):
    t = time.time()
    r = R.score(V.make(V.SPECS[name]))
    r["mults"] = V.mults(V.SPECS[name])
    print(name, {k: round(v["lut"], 4) for k, v in r["sigma"].items()}, round(time.time() - t), "s", flush=True)
    return name, r


if __name__ == "__main__":
    names = sys.argv[1:] or list(V.SPECS)
    with Pool(min(len(names), 12)) as p:
        res = dict(p.map(one, names))
    np.savez_compressed(R.HERE / "errs_ab.npz", **{f"{n}|{t}": r["err"][t] for n, r in res.items() for t in r["err"]})
    json.dump({n: dict(sigma=r["sigma"], failed=r["failed"], mults=r["mults"]) for n, r in res.items()}, open(R.HERE / "res_ab.json", "w"), indent=1)
