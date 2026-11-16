"""compare.py: firmware (bit-accurate) KF vs default official float KF vs our plain W / G, same muons, beam mode (prompt, 4 par).
Inputs (data dir, default cwd): kfc_{A,B}.npz (kf-compare/fit.py: truth, official track off0_*, our fits res[:, 0, v]; v=0 plain W, v=2 plain G, beam line d0=0+-10um)
                                fw_{A,B}.npz  (export.py of ntuple_{A,B}_fw.root: per-TP best-chi2 matched firmware track m_*).
Matching kfc muon -> ntuple TP row by (pt, eta, phi) of the TrackingParticle (float32, unique per muon).
1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); z0 mm, phi mrad, pT % of true pT, eta 1e-4 (same formulae as kf-compare/report.py).
Writes report.json and tables.md in cwd."""
import json, sys
from pathlib import Path
import numpy as np

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
PT = (2, 5, 10, 30, 65, 100, 135, np.inf)
BINS = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(PT[:-1], PT[1:])]
UNIT = dict(z0="mm", phi="mrad", pt="%", eta="1e-4")
REG = {"all": lambda e: np.ones(len(e), bool), "barrel": lambda e: np.abs(e) < 0.9, "endcap": lambda e: np.abs(e) >= 1.6}
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def s68(e):
    e = e[np.isfinite(e)]
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2) if len(e) >= 20 else np.nan


def key(pt, eta, phi):
    return np.stack([np.round(pt, 4), np.round(eta, 4), np.round(phi, 4)], 1)


def load(pref="fw"):
    K, F = {}, {}
    for n in "AB":
        for src, dst in ((np.load(DATA / f"kfc_{n}.npz"), K), (np.load(DATA / f"{pref}_{n}.npz"), F)):
            for k in src.files:
                if src[k].ndim:
                    dst.setdefault(k, []).append(src[k])
            if dst is K:
                dst.setdefault("sample", []).append(np.full(len(src["pt"]), n))
    K = {k: np.concatenate(v) for k, v in K.items()}
    F = {k: np.concatenate(v) for k, v in F.items()}
    # per-sample offset so rows of A and B stay separate
    fk = {tuple(r): i for i, r in enumerate(key(F["tp_pt"], F["tp_eta"], F["tp_phi"]))}
    assert len(fk) == len(F["tp_pt"]), "non-unique TP keys in ntuple"
    idx = np.array([fk.get(tuple(r), -1) for r in key(K["pt"], K["eta"], K["phi"])])
    return K, F, idx


def main():
    K, F, idx = load()
    n = len(K["pt"])
    found = idx >= 0
    g = lambda k: np.where(found, F[k][np.maximum(idx, 0)], np.nan)
    assert np.nanmax(np.abs(g("tp_z0") - K["z0h"])) < 0.05, "truth z0 mismatch (ntuple tp_z0 vs dump z0_helix; observed max 0.017 cm)"
    has_fw = found & (g("nmatch") > 0) & (g("m_pt") > 0)
    has_off = np.isfinite(K["off0_pt"])
    P = {v: K["res"][:, 0, v] for v in (0, 2)}
    ok_fit = np.isfinite(P[0]).all(1) & np.isfinite(P[2]).all(1)
    wfit = lambda p: dict(z0=10 * (p[:, 4] - K["z0h"]), phi=1e3 * wrap(p[:, 2] - K["phi"]), pt=100 * (1 / np.abs(p[:, 0]) / K["pt"] - 1), eta=1e4 * (p[:, 1] - K["eta"]))
    E = {"firmware KF (bit-accurate)": dict(z0=10 * (g("m_z0") - K["z0h"]), phi=1e3 * wrap(g("m_phi") - K["phi"]), pt=100 * (g("m_pt") / K["pt"] - 1), eta=1e4 * (g("m_eta") - K["eta"])),
         "official KF (float, default)": dict(z0=10 * (K["off0_z0"] - K["z0h"]), phi=1e3 * wrap(K["off0_phi"] - K["phi"]), pt=100 * (K["off0_pt"] / K["pt"] - 1), eta=1e4 * (K["off0_eta"] - K["eta"])),
         "plain W (ours)": wfit(P[0]), "plain G (ours, scattering)": wfit(P[2])}
    # extra variants of the firmware chain (same events, same tracklet+TM+DR input): float = same KF algorithm without integer emulation; sim = old TMTT float KF on the DR output
    extra = {}
    for pref, label in (("fw_float", "KF algorithm of firmware, double precision"), ("fw_sim", "TMTT float KF on the firmware DR output")):
        if all((DATA / f"{pref}_{n_}.npz").exists() for n_ in "AB"):
            K2, F2, idx2 = load(pref)
            assert (idx2 >= 0).all() and np.allclose(K2["pt"], K["pt"])
            g2 = lambda k, F2=F2, idx2=idx2: F2[k][idx2]
            h2 = (g2("nmatch") > 0) & (g2("m_pt") > 0)
            extra[label] = (h2, dict(z0=10 * (g2("m_z0") - K["z0h"]), phi=1e3 * wrap(g2("m_phi") - K["phi"]), pt=100 * (g2("m_pt") / K["pt"] - 1), eta=1e4 * (g2("m_eta") - K["eta"])), g2("m_nstub"))
    common = has_fw & has_off & ok_fit
    common2 = common.copy()   # diagnostic set: also every variant has a track
    for h2, _, _ in extra.values():
        common2 = common2 & h2
    out = dict(n_muons=int(n), n_fw=int(has_fw.sum()), n_off=int(has_off.sum()), n_common=int(common.sum()), n_fits=int(ok_fit.sum()), rows={}, eff={}, direct={})
    pt, eta = K["pt"], K["eta"]
    md = []
    for g_, rm in REG.items():
        m0 = common & rm(eta)
        md.append(f"\n### |eta| {g_}, common muons: firmware, official and our fits all present\n\nmuons per bin: " + ", ".join(f"{b}: {int((m0 & (pt >= lo) & (pt < hi)).sum())}" for b, (lo, hi) in zip(BINS, zip(PT[:-1], PT[1:]))) + "\n")
        for p in ("z0", "phi", "pt", "eta"):
            md.append(f"\n{p} [{UNIT[p]}]\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
            for name, e in E.items():
                v = [s68(e[p][m0 & (pt >= lo) & (pt < hi)]) for lo, hi in zip(PT[:-1], PT[1:])]
                out["rows"][f"{name}|{p}|{g_}"] = dict(zip(BINS, v))
                md.append(f"| {name} | " + " | ".join(f"{x:.4g}" for x in v) + " |")
    # diagnostic table: firmware vs its own variants on the muons where all four have a track
    DX = {"firmware KF (bit-accurate)": E["firmware KF (bit-accurate)"], "firmware chain, KF in double precision": extra["KF algorithm of firmware, double precision"][1],
          "firmware chain, TMTT float KF": extra["TMTT float KF on the firmware DR output"][1], "official KF (float, default)": E["official KF (float, default)"]}
    for g_, rm in REG.items():
        m0 = common2 & rm(eta)
        md.append(f"\n### DIAGNOSTIC |eta| {g_}: firmware variants, {int(m0.sum())} muons with a track in all four rows\n")
        for p in ("z0", "phi", "pt", "eta"):
            md.append(f"\n{p} [{UNIT[p]}]\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
            for name, e in DX.items():
                v = [s68(e[p][m0 & (pt >= lo) & (pt < hi)]) for lo, hi in zip(PT[:-1], PT[1:])]
                out["rows"][f"DIAG {name}|{p}|{g_}"] = dict(zip(BINS, v))
                md.append(f"| {name} | " + " | ".join(f"{x:.4g}" for x in v) + " |")
    # efficiency: fraction of the muons (kfc jobs = muons with offline rechits) with a matched (genuine, loose) track; per collection
    md.append("\n### efficiency: fraction of muons with >=1 genuine matched prompt track\n\n| |eta| | row | " + " | ".join(BINS) + " | all |\n|---|---|" + "---|" * (len(BINS) + 1))
    for g_, rm in REG.items():
        for name, h in (("firmware", has_fw), ("official", has_off)) + tuple((lab, v[0]) for lab, v in extra.items()):
            v = []
            for lo, hi in list(zip(PT[:-1], PT[1:])) + [(0, np.inf)]:
                m = rm(eta) & (pt >= lo) & (pt < hi)
                v.append(h[m].mean())
            out["eff"][f"{name}|{g_}"] = dict(zip(BINS + ["all"], v))
            md.append(f"| {g_} | {name} | " + " | ".join(f"{x:.4f}" for x in v) + " |")
    # |eta| slices at pT >= 30 GeV (scattering small): firmware vs official 1 sigma and their ratio
    md.append("\n### |eta| slices, pT >= 30 GeV, common muons: 1 sigma firmware / official (ratio)\n\n| |eta| | muons | z0 [mm] | phi [mrad] | pT [%] | eta [1e-4] |\n|---|---|---|---|---|---|")
    out["slices"] = {}
    for lo, hi in ((0, .4), (.4, .9), (.9, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4)):
        m = common & (pt >= 30) & (np.abs(eta) >= lo) & (np.abs(eta) < hi)
        cells = []
        for p in ("z0", "phi", "pt", "eta"):
            a, b = s68(E["firmware KF (bit-accurate)"][p][m]), s68(E["official KF (float, default)"][p][m])
            out["slices"][f"{lo}-{hi}|{p}"] = (a, b)
            cells.append(f"{a:.4g} / {b:.4g} ({a / b:.2f})")
        md.append(f"| {lo}-{hi} | {int(m.sum())} | " + " | ".join(cells) + " |")
    # muon-by-muon firmware - official on the common set: how far apart are the two KFs?
    md.append("\n### firmware minus official, same muon (common set): s68 of the difference and median\n\n| quantity | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
    dif = dict(z0=10 * (g("m_z0") - K["off0_z0"]), phi=1e3 * wrap(g("m_phi") - K["off0_phi"]), pt=100 * (g("m_pt") / K["off0_pt"] - 1), eta=1e4 * (g("m_eta") - K["off0_eta"]))
    for p in dif:
        v = [s68(dif[p][common & (pt >= lo) & (pt < hi)]) for lo, hi in zip(PT[:-1], PT[1:])]
        md_ = [float(np.nanmedian(dif[p][common & (pt >= lo) & (pt < hi)])) for lo, hi in zip(PT[:-1], PT[1:])]
        out["direct"][p] = dict(s68=dict(zip(BINS, v)), median=dict(zip(BINS, md_)))
        md.append(f"| {p} [{UNIT[p]}] s68 | " + " | ".join(f"{x:.4g}" for x in v) + " |")
        md.append(f"| {p} [{UNIT[p]}] median | " + " | ".join(f"{x:+.3g}" for x in md_) + " |")
    # stubs on the matched track
    nst_fw, nst_off = g("m_nstub"), K["nh"][:, 0]
    out["nstub"] = dict(fw_mean=float(np.nanmean(nst_fw[common])), off_mean=float(np.nanmean(nst_off[common])), frac_fw_lt_off=float(np.mean(nst_fw[common] < nst_off[common])),
                        frac_fw_gt_off=float(np.mean(nst_fw[common] > nst_off[common])), frac_equal=float(np.mean(nst_fw[common] == nst_off[common])))
    # sets: muons with fw but not official, and the reverse
    for lab, (h2, _, ns) in extra.items():
        out["nstub"][lab] = float(np.nanmean(ns[common2]))
    out["only_fw"] = int((has_fw & ~has_off).sum()); out["only_off"] = int((has_off & ~has_fw).sum())
    md.append(f"\nmuons {n}; firmware track {out['n_fw']}; official track {out['n_off']}; both {int((has_fw & has_off).sum())}; only firmware {out['only_fw']}; only official {out['only_off']}; common with fits {out['n_common']}. Stubs on the matched track: firmware {out['nstub']['fw_mean']:.3f}, official {out['nstub']['off_mean']:.3f}; fraction firmware < / = / > official: {out['nstub']['frac_fw_lt_off']:.3f} / {out['nstub']['frac_equal']:.3f} / {out['nstub']['frac_fw_gt_off']:.3f}\n")
    # the same table on every muon that has a firmware track (not only common)
    md.append("\n### firmware KF on all muons with a firmware track (not restricted to the common set)\n\n| |eta| | par | " + " | ".join(BINS) + " |\n|---|---|" + "---|" * len(BINS))
    for g_, rm in REG.items():
        for p in ("z0", "phi", "pt", "eta"):
            e = E["firmware KF (bit-accurate)"][p]
            v = [s68(e[has_fw & rm(eta) & (pt >= lo) & (pt < hi)]) for lo, hi in zip(PT[:-1], PT[1:])]
            out["rows"][f"firmware all|{p}|{g_}"] = dict(zip(BINS, v))
            md.append(f"| {g_} | {p} [{UNIT[p]}] | " + " | ".join(f"{x:.4g}" for x in v) + " |")
    (OUT / "report.json").write_text(json.dumps(out, indent=1))
    (OUT / "tables.md").write_text("\n".join(md))
    print("\n".join(md[:60]))
    print({k: out[k] for k in ("n_muons", "n_fw", "n_off", "n_common", "n_fits", "only_fw", "only_off", "nstub")})


if __name__ == "__main__":
    main()
