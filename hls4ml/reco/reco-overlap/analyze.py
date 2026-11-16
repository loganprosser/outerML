"""Counts of the discarded extra simhits, and W fits (mat=0) on the test tracks with the extra reco hits added. Writes results.json.
Run on lnx4555 from outerML:
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 RS_PROCS=24 ../venv/bin/python hls4ml/reco/reco-overlap/analyze.py"""
import importlib.util, json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fits", HERE.parent / "reco-study" / "fits.py")
fits = importlib.util.module_from_spec(spec); spec.loader.exec_module(fits)
R = dict(np.load(HERE.parent / "reco-hits" / "reco_hits.npz"))  # dict: a lazy NpzFile breaks across forked workers
E = dict(np.load(HERE / "extras.npz"))
nh = (R["reco"][:, :, 0] != -999).sum(1)
test_rows = np.flatnonzero(nh >= 3)[np.load(HERE.parent.parent / "hits-signal" / "data" / "split.npz")["test"]]
NAMES = ["a overlap (same layer, other module)", "b other layer/disk", "c same module"]
out = {"counts": {}}

def counts(rows, label):
    N = len(rows); inrow = np.zeros(len(nh), bool); inrow[rows] = True
    sel = inrow[E["trk"]]
    kept = (R["sim"][rows][:, :, 0] != -999).sum()
    c = {"tracks": int(N), "kept_simhits": int(kept), "extra_simhits": int(sel.sum())}
    barrel_kept = None
    for name, m in (("all", sel), ("barrel", sel & (E["subdet"] == 5)), ("endcap", sel & (E["subdet"] == 4))):
        for k, nm in enumerate(NAMES):
            mm = m & (E["cat"] == k)
            c[f"{nm} | {name} | extra simhits"] = int(mm.sum())
            c[f"{nm} | {name} | tracks"] = int(len(np.unique(E["trk"][mm])))
            c[f"{nm} | {name} | tracks frac"] = len(np.unique(E["trk"][mm])) / N
        c[f"any extra | {name} | tracks"] = int(len(np.unique(E["trk"][m])))
        c[f"any extra | {name} | tracks frac"] = len(np.unique(E["trk"][m])) / N
    c["extras with a reco hit, by cat"] = [int((sel & (E["cat"] == k) & E["hasreco"]).sum()) for k in range(3)]
    out["counts"][label] = c
    print(label, json.dumps(c, indent=1), flush=True)

counts(np.arange(len(nh)), "all selected muons")
counts(test_rows, "test tracks")

def build(row, cats):
    """hits, cov in slot order (kept first, then extras of that slot); count of added hits"""
    ks = np.flatnonzero(R["reco"][row][:, 0] != -999)
    ex = np.flatnonzero((E["trk"] == row))  # cheap enough via per-row index below
    return ks, ex

by_trk = {}
for j, t in enumerate(E["trk"]):
    by_trk.setdefault(int(t), []).append(j)

def one(job):
    row, cats = job
    ks = np.flatnonzero(R["reco"][row][:, 0] != -999)
    H, C, nadd = [], [], 0
    for k in ks:
        H.append(R["reco"][row][k]); C.append(fits.cov3(R["cov"][row][k]))
        for j in by_trk.get(row, []):
            if E["slot"][j] == k and E["cat"][j] in cats and E["hasreco"][j]:
                H.append(E["xyz"][j]); C.append(fits.cov3(E["cov"][j])); nadd += 1
    try:
        (pw, _), _ = fits.fit_wg(np.array(H, float), np.array(C, float), np.zeros(len(H)), mat=0.0)
        return pw, nadd
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.full(5, np.nan), nadd

VAR = {"baseline": (), "plus overlaps (a)": (0,), "plus all extras (a)+(b)": (0, 1)}
res = {}
with Pool(int(os.environ.get("RS_PROCS", 24))) as pool:
    for v, cats in VAR.items():
        r = pool.map(one, [(int(t), cats) for t in test_rows], chunksize=64)
        res[v] = (np.array([x[0] for x in r]), np.array([x[1] for x in r]))
        print(v, "done, failed", int(np.isnan(res[v][0]).any(1).sum()), flush=True)

truth = R["truth"][test_rows].astype(float)  # c, eta, phi, d0 cm, z0 cm
ok = ~np.any([np.isnan(res[v][0]).any(1) for v in VAR], axis=0)
out["failed_any_variant"] = int((~ok).sum())
s68 = lambda v: float(np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2)
def err(p):
    return {"d0 [um]": 1e4 * (p[:, 3] - truth[:, 3]), "z0 [mm]": 10 * (p[:, 4] - truth[:, 4]),
            "phi [mrad]": 1e3 * fits.wrap_angle_np(p[:, 2] - truth[:, 2]),
            "pT [% of true pT]": 100 * (np.abs(truth[:, 0] / p[:, 0]) - 1), "eta [1e-4]": 1e4 * (p[:, 1] - truth[:, 1])}
bar = np.abs(truth[:, 1]) < 0.9
has_a = res["plus overlaps (a)"][1] > 0
has_ab = res["plus all extras (a)+(b)"][1] > 0
subsets = {"all": ok, "barrel |eta|<0.9": ok & bar, "tracks with >=1 overlap hit (a)": ok & has_a,
           "tracks with >=1 overlap hit (a), barrel": ok & has_a & bar, "tracks with >=1 (a) or (b) hit": ok & has_ab}
out["fits"], out["n_tracks"] = {}, {k: int(m.sum()) for k, m in subsets.items()}
out["mean_added_hits_on_tracks_with_any"] = {v: float(res[v][1][res[v][1] > 0].mean()) for v in VAR if v != "baseline"}
for v in VAR:
    e = err(res[v][0])
    out["fits"][v] = {s: {p: s68(e[p][m]) for p in e} for s, m in subsets.items()}
for s in subsets:
    print(s, out["n_tracks"][s])
    for v in VAR:
        print("  %-26s" % v, {p: round(x, 3) for p, x in out["fits"][v][s].items()})
json.dump(out, open(HERE / "results.json", "w"), indent=1)
