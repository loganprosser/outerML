"""Is FastFit's z0 offset (FastFit - truth) the same constant across datasets, |eta| and pT?
Writes plots/z0_offset_bins.json (track count + median offset per bin) for build_deck.py.

Run from outerML (torch venv):  ../SimToRecoDL/venv/bin/python hls4ml/deck/z0_offset_check.py
FastFit is rerun from the hits of each CSV; results cached in hls4ml/deck/cache/ (safe to delete).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SN = HERE.parents[1] / "small-NN"
sys.path.insert(0, str(SN))
from pipeline_full import prepare_full_arrays  # noqa: E402

CACHE = HERE / "cache"
SETS = {"10μ, full η (training)": SN / "data/filtered_particles_noEta.csv",
        "10μ, |η| < 0.9 (old slides)": SN / "data/filtered_particles.csv",
        "6π, pT 0.5–50": SN / "newdata/converted/filtered_particles_6pion_1k_pt_0p5_50.csv",
        "ttbar PU200": SN / "newdata/converted/filtered_particles_ttbar_PU200.csv"}
ETA_BINS = [(lo, lo + 0.4) for lo in np.round(np.arange(0, 2.8, 0.4), 1)] + [(2.8, np.inf)]
PT_BINS = [(0, 2), (2, 5), (5, 10), (10, 30), (30, 100), (100, np.inf)]
MIN_TRACKS = 20  # no median below this


def cell(off):
    """Track count, median offset and a rough error on the median (1.25 x core width / sqrt N), um."""
    n = len(off)
    if n < MIN_TRACKS:
        return dict(n=n, median=None, err=None)
    s68 = np.diff(np.percentile(off, [15.87, 84.13]))[0] / 2
    return dict(n=n, median=float(np.median(off)), err=float(1.25 * s68 / np.sqrt(n)))


def fmt(c):
    return f"{c['n']:6d} " + ("    –" if c["median"] is None else f"{c['median']:5.0f}")


def main():
    CACHE.mkdir(exist_ok=True)
    out = {}
    for name, csv in SETS.items():
        a = prepare_full_arrays(csv, cache_path=CACHE / f"ffcache_{csv.stem}.npz")
        ok = np.ones(a["n_used"], bool)
        ok[np.array(a["n_fastfit_failures"], int)] = False
        off = (a["fast_fit_raw"][ok, 4] - a["y_truth_raw"][ok, 4]) * 1e4
        eta, pt = a["abs_eta"][ok], a["pt_gev"][ok]
        out[name] = dict(file=csv.name, all=cell(off),
                         eta={(f"≥{lo:.1f}" if np.isinf(hi) else f"{lo:.1f}–{hi:.1f}"): cell(off[(eta >= lo) & (eta < hi)]) for lo, hi in ETA_BINS},
                         pt={(f"≥{lo}" if np.isinf(hi) else f"{lo}–{hi}"): cell(off[(pt >= lo) & (pt < hi)]) for lo, hi in PT_BINS})
        assert sum(c["n"] for c in out[name]["eta"].values()) == len(off) == sum(c["n"] for c in out[name]["pt"].values())
        print(f"\n== {name} ({csv.name}): all {fmt(out[name]['all'])} ± {out[name]['all']['err']:.1f}")
        print("   |eta| " + " | ".join(f"{k}: {fmt(c)}" for k, c in out[name]["eta"].items()))
        print("   pT    " + " | ".join(f"{k}: {fmt(c)}" for k, c in out[name]["pt"].items()))
    (HERE / "plots" / "z0_offset_bins.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
