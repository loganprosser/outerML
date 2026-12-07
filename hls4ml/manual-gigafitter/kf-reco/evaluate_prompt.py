"""kf-reco: fair test of the official 4-parameter mode (d0 = 0): O4 and O4s on test_prompt (12,126 tracks, prompt: true d0 = 0 within 9 um), no LUT (the LUT is fitted on the displaced
train_disp, where d0 = 0 is wrong). Cells as evaluate_seeds.py but all on test_prompt: z0, phi, pT, eta x 4 |eta| regions x 5 pT groups = 80 cells (d0 excluded: pinned to 0, its 'error' is the
spread of the true d0).  W/T/L (paired bootstrap, 2000 resamples) vs the plain gigafit on test_prompt (gf.plain = out/test_prompt.npz P_err), and for z0 (the only parameter whose NN2 / deck
per-track errors exist on test_prompt) vs NN2 16x16 (5 nets, mean; mean prediction) and the deck Step 5 (10 nets, mean; mean prediction). Also O5 (5 par) as the like-for-like official row.
-> evaluate_prompt.json"""
import json, os, time, zlib
from multiprocessing import Pool
import numpy as np
import evaluate as EV
import gf
HERE = os.path.dirname(os.path.abspath(__file__)); GF = os.path.dirname(HERE)
EV.NB = 2000
T4 = ("z0", "phi", "pt", "eta")
CELLS = [(g, b) for g in EV.REG for b in range(len(EV.BINS))]
_G = {}
def cells(e, t):
    D = _G["D"]
    o = {f"{t}|{g}|{EV.BINS[b]}": EV.s68(e[EV.cell_mask(D, g, b)]) for g, b in CELLS}
    return o | {f"{t}|{g}|all": EV.s68(e[EV.REG[g](D["eta"])]) for g in EV.REG}
def wtl(a):
    row, ref, ts = a
    rng = np.random.default_rng(zlib.crc32(f"prompt|{row}|{ref}".encode())); D = _G["D"]
    per = {t: {"W": 0, "T": 0, "L": 0} for t in ts}; cl = {}
    for t in ts:
        for g, b in CELLS:
            m = EV.cell_mask(D, g, b); x = EV.boot(_G["E"][row][t][m], _G["R"][ref][t][m], rng)
            v = EV.verdict(x) if np.isfinite(x[0]) else "T"; per[t][v] += 1; cl[f"{t}|{g}|{EV.BINS[b]}"] = v
    return a, dict(per=per, all={k: sum(per[t][k] for t in ts) for k in "WTL"}, cells=cl)
if __name__ == "__main__":
    t0 = time.time()
    d = np.load(f"{GF}/data/test_prompt.npz"); D = dict(pt=d["pt"], eta=d["eta"])
    P = np.load(f"{HERE}/out/test_prompt.npz")
    ix = {t: i for i, t in enumerate(gf.PAR)}
    E = {r: {t: P[r + "_err"][:, ix[t]].astype(np.float64) for t in gf.PAR} for r in ("O4", "O4s", "O5", "P")}
    R = {"plain": E["P"]}
    run = lambda c, s: np.load(f"{GF}/runs/{c}_z0_16x16_lr0.003_s{s}.npz")["test_e"].astype(np.float64)
    for s in range(1, 6): R[f"nn2_s{s}"] = {"z0": run("2", s)}
    R["nn2_ens"] = {"z0": np.mean([R[f"nn2_s{s}"]["z0"] for s in range(1, 6)], 0)}
    import learn_vars as LV
    single = LV._deck_errors()
    for i, x in enumerate(single): R[f"deck_s{i + 1}"] = {"z0": x["z0"]}
    R["deck_ens"] = {"z0": EV.deck_step5()[0]["z0"]}
    for k in R: assert len(R[k]["z0"]) == len(D["pt"]), k
    _G.update(D=D, E=E, R=R)
    jobs = [(r, "plain", T4) for r in ("O4", "O4s", "O5")] + [(r, k, ("z0",)) for r in ("O4", "O4s", "O5") for k in R if k != "plain"]
    with Pool(int(os.environ.get("RK_PROCS", 40))) as p: W = dict(p.map(wtl, jobs, chunksize=1))
    out = dict(n_tracks=len(D["pt"]), units=dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4"), B=2000, s68={}, wtl={})
    for r in E: out["s68"][r] = {t: cells(E[r][t], t) for t in gf.PAR}
    out["s68"]["d0 note"] = "O4 / O4s d0 = true-d0 spread (d pinned to 0), not a resolution"
    for r in ("O4", "O4s", "O5"):
        w = {"plain": W[(r, "plain", T4)]}
        for name, keys in (("nn2_seeds_mean", [f"nn2_s{s}" for s in range(1, 6)]), ("deck_seeds_mean", [f"deck_s{i + 1}" for i in range(len(single))])):
            a = np.array([[W[(r, k, ("z0",))]["all"][x] for x in "WTL"] for k in keys]); w[name] = [float(v) for v in a.mean(0)]
        for k in ("nn2_ens", "deck_ens"): w[k] = W[(r, k, ("z0",))]["all"]
        out["wtl"][r] = w
    json.dump(out, open(f"{HERE}/evaluate_prompt.json", "w"), indent=1, default=float)
    for r, w in out["wtl"].items():
        print(r, "vs plain (z0,phi,pt,eta: 80 cells)", w["plain"]["all"], {t: w["plain"]["per"][t] for t in T4})
        print(r, "z0 only (20 cells) vs nn2 seeds mean", w["nn2_seeds_mean"], "nn2 ens", w["nn2_ens"], "deck seeds mean", w["deck_seeds_mean"], "deck ens", w["deck_ens"])
    for r in ("O4", "O4s", "O5", "P"): print(r, {t: round(out["s68"][r][t][f"{t}|all|all"], 4) for t in gf.PAR})
    print(f"{time.time() - t0:.0f} s")
