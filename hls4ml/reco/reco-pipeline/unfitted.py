"""Why tracks go without a road fit (< 3 stubs from the road), and whether they are the secondaries (|dxy| >= 1 mm).
Per track: the layer groups (barrel layer; endcap disk and side) of every lower cluster it made (owner = the tracking particle), its filled
radius slots, its own kept stubs (truth association) and the road's stubs. First reason that applies:
  few layers  : its lower clusters span < 3 layer groups (it never crosses 3 layers: decay, looper, produced far out)
  slot scheme : >= 3 layer groups but < 3 of the 6 radius slots filled (a slot keeps only its first simhit: two disks in one radius bin)
  stub window : >= 3 slots but < 3 of its own stubs kept (stubs/build.py window)
  road        : >= 3 own stubs but the road picked < 3
Writes out/unfitted_<sample>.json.

Run on lnx4555 from claude_autorun/outerML/hls4ml/reco/reco-pipeline:  ../../../../venv/bin/python unfitted.py ttbar_pu200
"""
import json
import sys

import numpy as np

import config as CFG

REASONS = ("fitted", "few layers", "slot scheme", "stub window", "road", "fit failed")
TP_BITS = 1 << 22  # > tracking particles per event


def layer_groups(T, C):
    """number of distinct layer groups among the lower clusters each track made"""
    ci, z, ev_off = C["i"], C["f"][:, 2], C["ev_off"]
    ev_of = np.repeat(np.arange(len(ev_off) - 1), np.diff(ev_off))
    m = (ci[:, 3] == 1) & (ci[:, 4] >= 0)
    gid = (ci[m, 1] == 5) * 64 + ci[m, 2] * 2 + ((ci[m, 1] == 4) & (z[m] > 0))
    assert ci[m, 2].max() < 32
    pairs = np.unique((ev_of[m] * TP_BITS + ci[m, 4]) * 128 + gid)
    keys, n = np.unique(pairs // 128, return_counts=True)
    k = T["event"] * TP_BITS + T["tp"]
    j = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
    return np.where(keys[j] == k, n[j], 0)


def main():
    sample = sys.argv[1]
    T, A, F, C = (np.load(CFG.OUT / f"{k}_{sample}.npz") for k in ("tracks", "assoc", "fits", "clusters"))
    groups = layer_groups(T, C)
    slots, own, road = (T["lower"] >= 0).sum(1), (A["truth"] >= 0).sum(1), (A["road"] >= 0).sum(1)
    fitted = np.isfinite(F["road_rob"]).all(1)
    reason = np.select([fitted, groups < 3, slots < 3, own < 3, road < 3], REASONS[:5], REASONS[5])
    sec = np.abs(T["truth"][:, 3]) >= 0.1
    pt, aeta, pdg = T["pt"], np.abs(T["truth"][:, 1]), np.abs(T["pdg"])
    species = np.select([pdg == 11, pdg == 13, pdg == 211, pdg == 321, pdg == 2212], ["e", "mu", "pi", "K", "p"], "other")
    splits = {"all": np.ones(len(pt), bool)}
    splits |= {f"pT {lo:g}-{hi:g}": (pt >= lo) & (pt < hi) for lo, hi in ((2, 3), (3, 5), (5, 10), (10, np.inf))}
    splits |= {f"|eta| {lo:g}-{hi:g}": (aeta >= lo) & (aeta < hi) for lo, hi in ((0, 0.9), (0.9, 1.6), (1.6, 2.4))}
    splits |= {s: species == s for s in ("e", "mu", "pi", "K", "p", "other")}
    out = dict(n=len(pt), secondary_fraction=float(sec.mean()), secondary_among_unfitted=float(sec[~fitted].mean()),
               fitted_by_input={k: float(np.isfinite(F[f"{k}_rob"]).all(1).mean()) for k in ("lower", "both", "stubs", "road")})
    for name, sub in (("prompt", ~sec), ("secondary", sec)):
        out[name] = {s: dict(n=int((m & sub).sum()), **{r: float(np.mean(reason[m & sub] == r)) for r in REASONS}) for s, m in splits.items() if (m & sub).sum()}
    (CFG.OUT / f"unfitted_{sample}.json").write_text(json.dumps(out, indent=1))
    print(f"{sample}: {out['n']:,} tracks, secondary {100 * out['secondary_fraction']:.1f}%, secondary among unfitted {100 * out['secondary_among_unfitted']:.1f}%")
    print("fitted by input:", {k: round(v, 4) for k, v in out["fitted_by_input"].items()})
    for name in ("prompt", "secondary"):
        print(f"[{name}] % of tracks:   " + " | ".join(f"{r:>11s}" for r in REASONS))
        for s, v in out[name].items():
            print(f"  {s:14s} n={v['n']:6d} " + " | ".join(f"{100 * v[r]:11.1f}" for r in REASONS))


if __name__ == "__main__":
    main()
