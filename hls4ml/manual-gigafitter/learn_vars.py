"""manual-gigafitter: per-track variables + net corrections for 'what the net after the fit learns' (run on the cluster through run.sh).
load(t) -> dict, one entry per test track of t's test set (z0: test_prompt, else test_disp), report units (d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4):
  fitted (plain fit = FastFit + 2 weighted Gauss-Newton steps, lin.py p_ref): c (FastFit signed curvature, c = -kappa / K_FF), q = sign(c), pt_fit [GeV],
      eta_fit, d0_fit [um], z0_fit [mm], phi_rel [mrad] = phi0 - phi of the innermost hit; sig = the plain fit's predicted sigma of t; nhits
  truth: pt, abseta (|eta|), d0_true [um], z0_true [mm]
  e_plain = plain-fit error of t (estimate - truth)
  nn3 [S, N]: NN3-alone 16x16 correction per seed (gf.py test_nn3; e_nn3 = e_plain + nn3), seeds sorted
  deck [10, N]: deck Step 5 correction per seed = the deck NET's own output = deck error - e_w (evaluate.deck_step5 with one seed at a time)
  e_w: error of the deck's own weighted fit (reco-final w_fit.npz, the fit the deck nets were trained on; d0 = FastFit d0 + w[:, 0]). It agrees with
      e_plain in 1 sigma to < 0.6 % but differs on 1.4-4.2 % of tracks, so deck corrections are measured against e_w, NN3 corrections against e_plain
  ok: finite in all of the above"""
import glob
import math

import numpy as np

import evaluate as EV

K_FF = 0.003 * 3.811


def _deck_errors():
    """evaluate.deck_step5 once per seed (it averages pred_all over seeds; here pred_all is cut to one seed at a time)"""
    WN = np.load(EV.RF / "w_nets_opt.npz")
    full = {k: WN[k] for k in WN.files}
    real, out = np.load, []
    for k in range(next(v for n, v in full.items() if n.endswith("_pred_all")).shape[0]):
        cut = {n: (v[k:k + 1] if n.endswith("_pred_all") else v) for n, v in full.items()}
        np.load = lambda p, *a, _c=cut, **kw: _c if str(p).endswith("w_nets_opt.npz") else real(p, *a, **kw)
        try:
            out.append(EV.deck_step5()[0])
        finally:
            np.load = real
    return out


_DECK = None


def _w_error(t):
    """error of the deck's weighted fit (no nets) in report units, as evaluate.deck_step5 with the net output set to 0"""
    tag = "prompt" if t == "z0" else "disp"
    w = np.load(EV.RF / "w_fit.npz")[f"{tag}_w"].astype(np.float64)
    d = np.load(EV.HERE.parents[0] / "fpga-config" / "data_reco" / f"test_{tag}.npz")
    X = d["X"].astype(np.float64)
    if t == "d0":
        return 1e4 * X[:, 3] + w[:, 0] - 1e4 * d["d0"]
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    y = dict(z0=lambda: 1e4 * (d["z0"] - X[:, 4]), phi=lambda: 1e6 * wrap(d["phi_t"] - X[:, 2]), pt=lambda: 100 * (np.abs(d["c_t"] / X[:, 0]) - 1),
             eta=lambda: 1e4 * (d["eta_t"] - X[:, 1]))[t]()
    if t == "pt":
        return 100 * ((1 + y / 100) / (1 + w[:, 3] / 100) - 1)
    return (w[:, EV.PAR.index(t)] - y) * dict(z0=1e-3, phi=1e-3, eta=1.0)[t]


def load(t):
    global _DECK
    d = np.load(EV.HERE / "data" / f"{EV.SET[t]}.npz")
    p, h, mk = d["p_ref"], d["h"], d["mk"]
    c = -p[:, 0] / K_FF
    phi1 = np.arctan2(h[:, 0, 1], h[:, 0, 0])
    v = dict(c=c, q=np.sign(c), pt_fit=K_FF / np.abs(p[:, 0]), eta_fit=np.arcsinh(p[:, 4]), d0_fit=-1e4 * p[:, 2], z0_fit=10 * p[:, 3],
             phi_rel=1e3 * ((p[:, 1] - phi1 + math.pi) % (2 * math.pi) - math.pi), nhits=mk.sum(1), pt=d["pt"], abseta=d["eta"],
             d0_true=1e4 * d["d0"], z0_true=10 * d["z0"])
    z0 = np.load(EV.HERE / "runs" / f"0_{t}_16x16_lr0.003_s1.npz")
    v["e_plain"], v["sig"] = z0["test_e"].astype(np.float64), z0["test_sig"].astype(np.float64)
    fs = sorted(glob.glob(str(EV.HERE / "runs" / f"3_{t}_16x16_lr0.003_s*.npz")))
    v["nn3"] = np.stack([np.load(f)["test_nn3"].astype(np.float64) for f in fs])
    v["nn3_seeds"] = [f.rsplit("_s", 1)[1][:-4] for f in fs]
    if _DECK is None:
        _DECK = _deck_errors()
    v["e_w"] = _w_error(t)
    v["deck"] = np.stack([dk[t] - v["e_w"] for dk in _DECK])
    v["ok"] = np.isfinite(v["e_plain"]) & np.isfinite(v["e_w"]) & np.isfinite(v["nn3"]).all(0) & np.isfinite(v["deck"]).all(0) & np.isfinite(p).all(1)
    return v


if __name__ == "__main__":  # check: NN3 correction reproduces its run's errors; deck seed mean reproduces results.json; shapes
    import json
    R = json.load(open(EV.HERE / "results.json"))
    for t in EV.PAR:
        v = load(t)
        e3 = np.load(sorted(glob.glob(str(EV.HERE / "runs" / f"3_{t}_16x16_lr0.003_s1.npz")))[0])["test_e"]
        ok = v["ok"]
        assert np.allclose(v["e_plain"][ok] + v["nn3"][0][ok], e3[ok], atol=1e-6 * np.nanstd(e3)), t
        dm = v["e_w"] + v["deck"].mean(0)
        # pT errors are relative (not additive), so the mean of per-seed corrections differs slightly from the error of the mean prediction
        assert abs(EV.s68(dm) / R["rows"]["deck5"][f"{t}|all|all"] - 1) < (5e-3 if t == "pt" else 2e-3), (t, EV.s68(dm), R["rows"]["deck5"][f"{t}|all|all"])
        print(t, "tracks", len(ok), "ok", int(ok.sum()), "nn3 seeds", v["nn3_seeds"], "deck seeds", len(v["deck"]),
              "s68 plain / deck W fit / nn3 s1 / deck mean:", round(EV.s68(v["e_plain"]), 4), round(EV.s68(v["e_w"]), 4), round(EV.s68(e3), 4), round(EV.s68(dm), 4),
              "| tracks where W and plain fit differ by > 1% of 1 sigma:", round(float(np.mean(np.abs(v["e_w"] - v["e_plain"]) > 0.01 * EV.s68(v["e_plain"]))), 4))
