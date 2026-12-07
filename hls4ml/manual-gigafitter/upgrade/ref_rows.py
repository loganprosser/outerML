"""manual-gigafitter/upgrade: (1) are the earlier studies' tracks manual-gigafitter's test tracks?  (2) the earlier studies' per-track rows on those tracks, in report units.
  same_tracks.json : array comparisons of truth (d0, z0, c_t, eta_t, phi_t, pt, |eta|) and of the FastFit parameters between manual-gigafitter/data/test_*.npz and the other sources:
                     fpga-config/data_reco, data_recor2 (reco-study R2), reco-limits/limits.npz (pt, |eta|), best_vs_sim_reco.npz (reco-improve), reco-allhits/fits_test_*.npz, reco-study/lin.json (1 sigma)
  ref.npz          '{set}|R2|e' (reco-study's converged robust fit, both sensors; data_recor2 X[:, :5]), '{set}|R2lut|e' (+ the table of analyze.py lut(), refit here on data_recor2/train_disp with
                   fits_upgrade's code: the check of the code U3 uses), 'test_disp|R2chosen|e' (reco-improve "R2 chosen + LUT": chi2 cluster choice among truth-matched candidates; NOT FPGA-realistic),
                   'limit|{cal+ms,both}|sigma' [N,5] per-track Cramer-Rao sigma (reco-limits floors; test_disp tracks), same units (z0 mm).
Run:  bash run.sh ref_rows.py"""
import json
from pathlib import Path

import numpy as np

import fits_upgrade as FU

HERE = Path(__file__).resolve().parent
HL = HERE.parents[1]
FC, RL = HL / "fpga-config", HL / "reco"
OLD = HERE.parent / "data"
PAR = ("d0", "z0", "phi", "pt", "eta")
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def target(d, t):
    """fpga-config/train.py target(): the exact correction to the base fit X[:, :5] in train.py's units"""
    return dict(d0=lambda: 1e4 * d["d0"], z0=lambda: 1e4 * (d["z0"] - d["X"][:, 4]), phi=lambda: 1e6 * wrap(d["phi_t"] - d["X"][:, 2]),
                pt=lambda: 100 * (np.abs(d["c_t"] / d["X"][:, 0]) - 1), eta=lambda: 1e4 * (d["eta_t"] - d["X"][:, 1]))[t]()


def base_err(d, t):
    """error of the base fit X[:, :5] (reco-study analyze.py err(t, d, 0)): d0 um, z0 um, phi mrad, pT %, eta 1e-4"""
    y = target(d, t) - (1e4 * d["X"][:, 3] if t == "d0" else 0.0)
    return y if t == "pt" else -y * (1e-3 if t == "phi" else 1.0)


def eq(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return dict(equal=bool(a.shape == b.shape and np.array_equal(a, b)), max_abs_diff=float(np.abs(a - b).max()) if a.shape == b.shape else None, n=int(a.shape[0]))


def s68(e):
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)


def main():
    out, same = {}, {}
    lim = np.load(RL / "reco-limits" / "limits.npz")
    B = np.load(RL / "best_vs_sim_reco.npz")
    lin = json.load(open(RL / "reco-study" / "lin.json"))
    Ltr = dict(np.load(FC / "data_recor2" / "train_disp.npz"))
    n = len(Ltr["d0"])
    unm = (np.arange(n) // (n // 32)) % 2 == 0  # analyze.py: un-mirrored copies for z0
    Lut = {}
    for i, t in enumerate(PAR):
        e = base_err(Ltr, t)
        Lut[t] = FU.fit_lut(e, Ltr["X"][:, 0], Ltr["X"][:, 1], unm if t == "z0" else np.ones(n, bool))
    for name in ("test_prompt", "test_disp"):
        M = dict(np.load(OLD / f"{name}.npz"))
        R0 = dict(np.load(FC / "data_reco" / f"{name}.npz"))
        R2 = dict(np.load(FC / "data_recor2" / f"{name}.npz"))
        AH = dict(np.load(RL / "reco-allhits" / f"fits_{name}.npz"))
        s = same[name] = {}
        for k in ("d0", "z0", "c_t", "eta_t", "phi_t", "pt", "eta"):
            s[f"data_reco {k}"] = eq(M[k], R0[k])
            s[f"data_recor2 {k}"] = eq(M[k], R2[k])
        s["data_reco FastFit X[:, :5] vs manual ff"] = eq(M["ff"], R0["X"][:, :5])
        for k, kk in (("d0", "d_d0"), ("z0", "d_z0"), ("c_t", "d_c_t"), ("eta_t", "d_eta_t"), ("phi_t", "d_phi_t"), ("pt", "pt"), ("eta", "eta_abs")):
            s[f"reco-allhits {k}"] = eq(M[k], AH[kk])
        if name == "test_disp":
            s["limits.npz mu_pt"], s["limits.npz mu_eta"] = eq(M["pt"], lim["mu_pt"]), eq(M["eta"], lim["mu_eta"])
            for k in ("pt", "eta", "d0", "z0", "c_t"):
                s[f"best_vs_sim_reco {k}"] = eq(M[k], B[f"test_disp|truth|{k}"])
        # R2 and R2 + LUT
        e = np.stack([base_err(R2, t) for t in PAR], 1)
        el = np.stack([FU.apply_lut(Lut[t], e[:, i], R2["X"][:, 0], R2["X"][:, 1], t) for i, t in enumerate(PAR)], 1)
        for k, x in (("R2", e), ("R2lut", el)):
            x = x.copy()
            x[:, 1] /= 1e3  # z0 um -> mm
            out[f"{name}|{k}|e"] = x
        print(name, "R2", [round(s68(out[f"{name}|R2|e"][:, i]), 4) for i in range(5)], "R2 + LUT", [round(s68(out[f"{name}|R2lut|e"][:, i]), 4) for i in range(5)], flush=True)
    for k in ("d0", "z0", "phi", "pt", "eta"):
        pass
    r = np.stack([lim[f"mu_err|fit_reco|{t}"] for t in PAR], 1).astype(np.float64)
    r[:, 1] /= 1e3
    out["test_disp|R2chosen|e"] = r
    for v in ("cal+ms", "both"):
        f = lim[f"mu_floor|{v}"].astype(np.float64).copy()
        f[:, 1] /= 1e3
        out[f"limit|{v}|sigma"] = f
    same["lin.json 1 sigma (lower, odr 2 steps) vs manual-gigafitter plain"] = {t: dict(lin=lin["test_disp"][t]["lower, odr 2 steps"]["all"]) for t in PAR}
    json.dump(same, open(HERE / "same_tracks.json", "w"), indent=1)
    np.savez(HERE / "ref.npz", **out)
    bad = {n: [k for k, v in s.items() if isinstance(v, dict) and "equal" in v and not v["equal"]] for n, s in same.items()}
    print("sources that differ from manual-gigafitter's tracks:", bad, flush=True)


if __name__ == "__main__":
    main()
