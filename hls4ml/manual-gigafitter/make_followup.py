"""manual-gigafitter follow-up (followup.tex): tables from the five studies' json -> fu_*.tex and numbers_followup.json (runs locally, numpy only)
fu_stubs.tex   A: 1 sigma on the official L1 stubs (gun17, all |eta|), DSP        stubs/results_nets_g17.json
fu_stubs_wl.tex A: cells better / worse against the official and the improved KF, gun17 and PU200     stubs/results_nets_{g17,pu}.json
fu_kfreco.tex  C: Kalman filters on the gigafitter's reco hits                    kf-reco/kf_reco.json, numbers.json
fu_fixed.tex   D: field-corrected fit, one chi2 hit removal, NN3                  bias/fixed_nets_real.json (pT corrections applied as pT/(1-c/100)), bias/bias.json
fu_upgrade.tex B, E: both sensors, hit removal, LUT, field, nets                  upgrade/results_upgrade.json, upgrade/results_nets.json, recipe/recipe.json
DSP rule (both papers): fits x fit + networks; one fit for the fit alone and for NN3 (the five networks read one fit); five fits with NN1 or NN2 (one pipeline per
parameter); a Kalman filter counts once. FastFit is not counted. Multiplications x 22 / 108, rounded up per network; no synthesis."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
J = lambda p: json.load(open(HERE / p))
PAR = ("d0", "z0", "phi", "pt", "eta")
FMT = dict(d0="{:.1f}", z0="{:.3f}", phi="{:.3f}", pt="{:.2f}", eta="{:.2f}")
num = {}


def f(t, x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else FMT[t].format(x)


def wl(d, mean=False):
    """cells better / worse; mean=True for one-net rows (counts averaged over seeds)"""
    return f"{float(d['W']):.1f} / {float(d['L']):.1f}" if mean else f"{float(d['W']):.0f} / {float(d['L']):.0f}"


# ---------------- A: stubs ----------------
G, P = J("stubs/results_nets_g17.json"), J("stubs/results_nets_pu.json")
ONE = lambda c: f"NN{c} 16x16, one net (mean over seeds)"
FIT_S = 265
nets = {c: G["beam"]["dsp"][c]["nets"] for c in ("2", "3", "123")}
A_ROWS = [("official KF", "official Kalman filter", "79 / 111"), ("official KF + LUT", "official Kalman filter + LUT", "79 / 111"),
          ("firmware KF", "firmware Kalman filter", "--"), ("improved KF + LUT", "improved Kalman filter + LUT", "185--308"),
          ("Frankenstein c 16x16", r"improved filter + $16\times16$ net (Frankenstein)", "1,711--1,834"),
          ("gigafit, raw stubs", "gigafitter, raw stubs", f"{FIT_S}"), ("gigafit + Lorentz", "gigafitter + Lorentz shift", f"{FIT_S}"),
          ("gigafit + Lorentz + LUT", "gigafitter + Lorentz shift + LUT", f"{FIT_S}"),
          (ONE("3"), "gigafitter + NN3, one net", f"{FIT_S + nets['3']:,}"), (ONE("2"), "gigafitter + NN2, one net", f"{5 * FIT_S + nets['2']:,}"),
          (ONE("123"), "gigafitter + all three, one net", f"{5 * FIT_S + nets['123']:,}"), ("Cramer-Rao limit (L4m)", r"Cram\'er--Rao reference", "--")]
COLS = [("beam", "pt", "2-5"), ("beam", "pt", ">=135"), ("beam", "z0", "2-5"), ("beam", "z0", ">=135"), ("beam", "phi", "2-5"), ("beam", "phi", ">=135"),
        ("free", "d0", "2-5"), ("free", "d0", ">=135")]
FS = dict(d0="{:.0f}", z0="{:.2f}", phi="{:.3f}", pt="{:.2f}")
lines, num["stubs"] = [], {"n_beam": G["beam"]["notes"]["n_common"], "n_free": G["free"]["notes"]["n_common"], "nets_dsp": nets, "fit_dsp": FIT_S, "rows": {}}
for key, lab, dsp in A_ROWS:
    vals = []
    for mode, t, b in COLS:
        s = G[mode]["sigma"].get(key, {})
        v = s.get(f"{t}|all|{b}")
        vals.append(None if v is None else float(v))
    num["stubs"]["rows"][lab] = dict(dsp=dsp, s68={f"{t}|{b}": v for (m, t, b), v in zip(COLS, vals)})
    lines.append(f"{lab} & {dsp} & " + " & ".join("--" if v is None else FS[t].format(v) for (m, t, b), v in zip(COLS, vals)) + r" \\")
    if key in ("Frankenstein c 16x16", "gigafit + Lorentz + LUT"):
        lines.append(r"\midrule")
(HERE / "fu_stubs.tex").write_text("\n".join(lines) + "\n")

W_ROWS = [("gigafit, raw stubs", "gigafitter, raw stubs"), ("gigafit + Lorentz", "+ Lorentz shift"), ("gigafit + Lorentz + LUT", "+ Lorentz shift + LUT"),
          (ONE("3"), "+ NN3, one net"), (ONE("2"), "+ NN2, one net"), (ONE("123"), "+ all three, one net")]
lines, num["stubs"]["wl"] = [], {}
for key, lab in W_ROWS:
    c = []
    for R, mode, ref in ((G, "beam", "official KF"), (G, "free", "official KF"), (G, "beam", "improved KF + LUT"), (G, "free", "improved KF + LUT"),
                         (P, "beam", "official KF"), (P, "beam", "improved KF + LUT")):
        w = R[mode]["wtl"][f"{key} vs {ref}"]["count"]
        c.append(wl(w, key.startswith("NN")))
    num["stubs"]["wl"][lab] = c
    lines.append(f"{lab} & " + " & ".join(c) + r" \\")
for key, lab in ((ONE("123"), "+ all three, one net, vs Frankenstein"),):
    w1, w2 = G["beam"]["wtl"][f"{key} vs Frankenstein c 16x16"]["count"], G["free"]["wtl"][f"{key} vs Frankenstein c 16x16"]["count"]
    num["stubs"]["wl_vs_frankenstein_123"] = [wl(w1, True), wl(w2, True)]
for c_ in ("2", "3", "123"):
    num["stubs"][f"wl_nn{c_}_vs_lut"] = [wl(G["beam"]["wtl"][f"{ONE(c_)} vs gigafit + Lorentz + LUT"]["count"], True), wl(G["free"]["wtl"][f"{ONE(c_)} vs gigafit + Lorentz + LUT"]["count"], True)]
    num["stubs"][f"wl_nn{c_}_vs_frankenstein"] = [wl(G["beam"]["wtl"][f"{ONE(c_)} vs Frankenstein c 16x16"]["count"], True), wl(G["free"]["wtl"][f"{ONE(c_)} vs Frankenstein c 16x16"]["count"], True)]
(HERE / "fu_stubs_wl.tex").write_text("\n".join(lines) + "\n")

# ---------------- C: Kalman filters on reco hits ----------------
K = J("kf-reco/kf_reco.json")
N1 = J("numbers.json")["single"]["2"]
dk = K["revision_2026-12-02"]["dsp"]
gf243 = dk["gigafit fit 2 (2 GN steps), cost.py counting (88 + 11 per hit, 80 per solve), 5.203 hits"]["dsp"]
nn2_nets = J("numbers.json")["single"]["2"]["dsp"] - 5 * 392
plain = {t: K["refs"]["plain"]["s68"][f"{t}|all|all"] for t in PAR}
nn2 = {t: float(np.mean([K["refs"][f"nn2_s{s}"]["s68"][f"{t}|all|all"] for s in range(1, 6)])) for t in PAR}
C_ROWS = [("plain", "plain gigafitter (fit 2)", gf243, plain, "--", f"0.0 / {N1['better_mean']:.1f}"),
          ("P+LUT", "plain gigafitter + LUT", gf243, None, None, None),
          ("nn2", "gigafitter + NN2, one net", 5 * gf243 + nn2_nets, nn2, f"{N1['better_mean']:.1f} / {N1['worse_mean']:.1f}", "--"),
          ("O5", "official-model filter", dk["O5 (official model, 5 par), 3D-hit form, 2 linearisations"]["dsp"], None, None, None),
          ("O5+LUT", "official-model filter + LUT", dk["O5 (official model, 5 par), 3D-hit form, 2 linearisations"]["dsp"], None, None, None),
          ("I2", "improved filter", dk["I2 (improved, 2 linearisations), 3D-hit form"]["dsp"], None, None, None),
          ("I2+LUT", "improved filter + LUT", dk["I2 (improved, 2 linearisations), 3D-hit form"]["dsp"], None, None, None)]
lines, num["kfreco"] = [], {"gigafit_dsp_costpy": gf243, "gigafit_dsp_linpy_6hits": 392, "nn2_nets_dsp": nn2_nets, "rows": {}}
for key, lab, dsp, s, wp, wn in C_ROWS:
    if s is None:
        r = K["rows"][key]
        s = {t: r["s68"][f"{t}|all|all"] for t in PAR}
        wp, wn = wl(r["wtl"]["plain"]["all"]), wl(r["wtl"]["nn2_seeds_mean"], True)
    num["kfreco"]["rows"][lab] = dict(dsp=dsp, s68=s, vs_plain=wp, vs_nn2=wn)
    lines.append(f"{lab} & {dsp:,} & {wp} & {wn} & " + " & ".join(f(t, s[t]) for t in PAR) + r" \\")
    if key in ("nn2",):
        lines.append(r"\midrule")
(HERE / "fu_kfreco.tex").write_text("\n".join(lines) + "\n")

# ---------------- D: field-corrected fit ----------------
F, BJ = J("bias/fixed_nets_real.json"), J("bias/bias.json")
fd = F["dsp"]["rows_five_parameters_fit_shared"]
D_ROWS = [("plain", "plain fit", fd["plain"]), ("lut", r"plain fit + $|\eta|$ LUT", fd["plain"]), ("plain+nn", "plain fit + NN3, one net", fd["plain+nn"]),
          ("fix", "field-corrected fit", fd["fix"]), ("fix+nn", "field-corrected + NN3, one net", fd["fix+nn"]),
          ("fixrm", "field-corrected + hit removal", fd["fixrm"]), ("fixrm+nn", "field + removal + NN3, one net", fd["fixrm+nn"])]
lines, num["fixed"] = [], {"rows": {}, "pt_net_rows": F["meta"]["pt_net_rows"]}
for key, lab, dsp in D_ROWS:
    if key == "lut":
        s = {t: BJ["params"][t]["rows"]["lut_eta"]["s68_all"] for t in PAR}
        wp = wn = "--"
    else:
        tg = F["targets"]
        s = {t: (float(np.mean([tg[t]["s68_all"][f"{key}{k}"] for k in range(1, 6)])) if key.endswith("+nn") else tg[t]["s68_all"][key]) for t in PAR}
        w = F["wtl"][key]
        net = key.endswith("+nn")
        wp = "--" if w["vs_plain"] is None else wl(w["vs_plain"].get("one_mean") or w["vs_plain"]["one"], net)
        wn = "--" if w["vs_plain_nn3"] is None or key == "plain" else wl(w["vs_plain_nn3"].get("one_mean") or w["vs_plain_nn3"]["one"], True)
    num["fixed"]["rows"][lab] = dict(dsp=dsp, s68=s, vs_plain=wp, vs_plain_nn3=wn)
    lines.append(f"{lab} & {dsp:,} & {wp} & {wn} & " + " & ".join(f(t, s[t]) for t in PAR) + r" \\")
(HERE / "fu_fixed.tex").write_text("\n".join(lines) + "\n")
num["fixed"]["diff_all_tracks_pt"] = F["targets"]["pt"]["diff_all_tracks"]

# ---------------- B, E: upgraded hits ----------------
U, UN, E = J("upgrade/results_upgrade.json"), J("upgrade/results_nets.json"), J("recipe/recipe.json")
ud = U["dsp"]
nets_u = {c: UN["dsp"][f"U2 + {c}"] - ud["U2"] for c in ("NN2", "all three")}


def s_row(R, key):
    r = R["rows"][key]
    if r.get("s68_seeds"):
        return {t: float(np.mean([r["s68_seeds"][str(s)][f"{t}|all|all"] for s in r["seeds"]])) for t in PAR}
    return {t: r["s68"][f"{t}|all|all"] for t in PAR}


def w_mean(d):
    v = list(d.values())
    return {k: float(np.mean([x["all"][k] for x in v])) for k in ("W", "L")}


B_ROWS = [("U0", "plain fit (U0)", ud["U0"], U, "U0"), ("NN2", "plain fit + NN2, one net", 5 * 392 + nn2_nets, U, "NN2"),
          ("U1", "both sensors, 2 steps", ud["U1"], U, "U1"), ("U2L", "lower sensor + hit removal", ud["U2L"], U, "U2L"),
          ("U2", "both sensors + removal (U2)", ud["U2"], U, "U2"), ("U3", "U2 + LUT", ud["U3"], U, "U3"),
          ("U2F", "U2 + field correction", E["dsp"]["U2F"] if isinstance(E["dsp"], dict) and "U2F" in E["dsp"] else None, UN, "U2F"),
          ("U4b", "one hit per layer + U2 recipe", ud["U4b"], U, "U4b"),
          ("U2 + NN2", "U2 + NN2, one net", 5 * ud["U2"] + nets_u["NN2"], UN, "U2 + NN2"),
          ("U2 + all three", "U2 + all three, one net", 5 * ud["U2"] + nets_u["all three"], UN, "U2 + all three"),
          ("limit", r"Cram\'er--Rao reference", None, U, "limit")]
lines, num["upgrade"] = [], {"rows": {}, "nets_dsp": nets_u}
for key, lab, dsp, R, rk in B_ROWS:
    s = s_row(R, rk)
    if key == "U0" or key == "limit":
        w0 = "--"
    elif key in ("U2F",):
        a = E["wtl_mean"]["U2F|vs|U0"]["all"]  # [W, T, L]
        w0 = wl({"W": a[0], "L": a[2]})
    elif key in ("U2 + NN2", "U2 + all three"):
        w0 = wl(w_mean(UN["wtl"][f"{key}|vs|U0"]), True)
    else:
        w0 = wl(w_mean(U["wtl"][f"{key}|vs|U0"]), key == "NN2")
    if key in ("U2 + NN2", "U2 + all three"):
        w2 = wl(w_mean(UN["wtl"][f"{key}|vs|U2"]), True)
    else:
        w2 = "--"
    num["upgrade"]["rows"][lab] = dict(dsp=dsp, s68=s, vs_U0=w0, vs_U2=w2)
    lines.append(f"{lab} & {'--' if dsp is None else f'{dsp:,}'} & {w0} & {w2} & " + " & ".join(f(t, s[t]) for t in PAR) + r" \\")
    if key in ("NN2", "U4b"):
        lines.append(r"\midrule")
(HERE / "fu_upgrade.tex").write_text("\n".join(lines) + "\n")
json.dump(num, open(HERE / "numbers_followup.json", "w"), indent=1, default=float)
for p in ("fu_stubs", "fu_stubs_wl", "fu_kfreco", "fu_fixed", "fu_upgrade"):
    print(f"== {p}"), print((HERE / f"{p}.tex").read_text())
