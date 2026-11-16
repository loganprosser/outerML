import json, sys, time
from multiprocessing import Pool
import numpy as np
import runner as R
import variants_d as V


def one(name):
    t = time.time()
    fn = V.make(V.SPECS[name])
    r = R.score(fn)
    r["mults"] = V.mults(V.SPECS[name])
    r["entries"], r["entries_by_level"] = fn.state["entries"], fn.state["miss"]
    print(name, {k: round(v["lut"], 4) for k, v in r["sigma"].items()}, "entries", r["entries"], round(time.time() - t), "s", flush=True)
    return name, r


if __name__ == "__main__":
    names = [n for n in V.SPECS if not sys.argv[1:] or any(a in n for a in sys.argv[1:])]
    with Pool(min(len(names), 24)) as p:
        res = dict(p.map(one, names))
    np.savez_compressed(R.HERE / "errs_d.npz", **{f"{n}|{t}": r["err"][t] for n, r in res.items() for t in r["err"]})
    json.dump({n: dict(sigma=r["sigma"], failed=r["failed"], mults=r["mults"], entries=r["entries"], levels=r["entries_by_level"]) for n, r in res.items()}, open(R.HERE / "res_d.json", "w"), indent=1)
