"""nnbox: results_nnbox_{g17,pu}.json -> tables_nnbox.md (primary W/T/L per seed and bootstrap seed, per parameter, 1 sigma tables, pT-bin changes, seed spread, DSP). Local python3 (numpy only)."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
SEEDS = ("s42", "s1337", "s2024")
IMPL = "improved KF + LUT"
R = {t: json.load(open(HERE / f"results_nnbox_{t}.json")) for t in ("g17", "pu")}
row = lambda arm, sz, sd, s="c": f"{arm} + net {s} {sz} {sd}"
L = []
f3 = lambda c: "{W}/{T}/{L}".format(**c)


def cnt(t, mode, r, f, bs):
    return R[t][mode]["wtl"][f"{r} vs {f} | b{bs}"]["count"]


def pp(t, mode, r, f, bs):
    return R[t][mode]["wtl_param"][f"{r} vs {f} | b{bs}"]


def wtl_block(title, pairs):
    """pairs: list of (label, row(sd), ref(sd)) -> table: per test, mode: per seed (b7 | b8) and seed mean"""
    L.append(f"\n### {title}\n")
    L.append("| comparison | test | mode | " + " | ".join(f"{sd} (b7 / b8)" for sd in SEEDS) + " | mean over seeds (b7 / b8) | mean3 (b7) | best9 (b7) |\n|---|---|---|" + "---|" * 6)
    for lab, rf, ff in pairs:
        for t in ("g17", "pu"):
            for mode in ("beam", "free"):
                cells, means = [], []
                for sd in SEEDS:
                    cells.append(" / ".join(f3(cnt(t, mode, rf(sd), ff(sd), bs)) for bs in (7, 8)))
                mm = []
                for bs in (7, 8):
                    a = np.array([[cnt(t, mode, rf(sd), ff(sd), bs)[k] for k in "WTL"] for sd in SEEDS]).mean(0)
                    mm.append("/".join(f"{x:.1f}" for x in a))
                ex = []
                for sd in ("mean3", "best9"):
                    try:
                        ex.append(f3(cnt(t, mode, rf(sd), ff(sd), 7)))
                    except KeyError:
                        ex.append("-")
                L.append(f"| {lab} | {t} | {'beam 112' if mode == 'beam' else 'd0 28'} | " + " | ".join(cells) + f" | {' / '.join(mm)} | {ex[0]} | {ex[1]} |")


def param_block(title, rf, ff):
    L.append(f"\n### {title}: W/T/L per parameter (28 cells each), per seed, bootstrap seed 7 (8 in brackets when different)\n")
    L.append("| test | seed | z0 | phi | pT | eta | d0 |\n|---|---|---|---|---|---|---|")
    for t in ("g17", "pu"):
        for sd in SEEDS:
            v = []
            for p in ("z0", "phi", "pt", "eta", "d0"):
                mode = "free" if p == "d0" else "beam"
                a, b = (f3(pp(t, mode, rf(sd), ff(sd), bs)[p]) for bs in (7, 8))
                v.append(a if a == b else f"{a} ({b})")
            L.append(f"| {t} | {sd} | " + " | ".join(v) + " |")


def sig(t, p, r, b, g="all"):
    mode = "free" if p == "d0" else "beam"
    return R[t][mode]["sigma"][r][f"{p}|{g}|{b}"]


def sig_mean(t, p, rf, b, g="all"):
    return float(np.mean([sig(t, p, rf(sd), b, g) for sd in SEEDS]))


def sigma_block(t):
    rows = [("improved KF + LUT (harness)", lambda sd: IMPL), ("B1 + LUT", lambda sd: "B1 + LUT"), ("Frankenstein c 16x16 (kf-nn original net)", lambda sd: "Frankenstein c 16x16"),
            ("K4c + net c 8x8 (control, mean of 3 seeds)", lambda sd: row("K4c", "8x8", sd)), ("K4c + net c 16x16 (control, mean of 3 seeds)", lambda sd: row("K4c", "16x16", sd)),
            ("B1 + net c 8x8 (mean of 3 seeds)", lambda sd: row("B1", "8x8", sd)), ("B1 + net c 16x16 (mean of 3 seeds)", lambda sd: row("B1", "16x16", sd)),
            ("B1 + net c 64x64 (mean of 3 seeds)", lambda sd: row("B1", "64x64", sd)), ("B1 + net c_ep 16x16 (mean of 3 seeds)", lambda sd: row("B1", "16x16", sd, "c_ep"))]
    L.append(f"\n### 1 sigma, all |eta|, {t}: 2-5 / 10-30 / >=135 GeV\n")
    L.append("| row | z0 [mm] | eta [1e-4] | pT [% of pT] | phi [mrad] | d0 [um] |\n|---|---|---|---|---|---|")
    for lab, rf in rows:
        v = []
        for p in ("z0", "eta", "pt", "phi", "d0"):
            try:
                v.append(" / ".join(f"{np.mean([sig(t, p, rf(sd), b) for sd in SEEDS]):.4g}" for b in ("2-5", "10-30", ">=135")))
            except KeyError:
                v.append("-")
        L.append(f"| {lab} | " + " | ".join(v) + " |")


def change_block(t, lab, rf, ff):
    L.append(f"\n### {lab}, {t}: change of 1 sigma per pT bin, all |eta| [% of the reference 1 sigma; mean of 3 seeds; negative = better]\n")
    L.append("| parameter | " + " | ".join(f"{b} GeV" for b in BINS) + " |\n|---|" + "---|" * len(BINS))
    for p in ("z0", "eta", "pt", "phi", "d0"):
        v = [100 * (np.mean([sig(t, p, rf(sd), b) / sig(t, p, ff(sd), b) for sd in SEEDS]) - 1) for b in BINS]
        L.append(f"| {p} | " + " | ".join(f"{x:+.1f}" for x in v) + " |")


def spread_block(t):
    L.append(f"\n### Seed spread, {t}: (max - min) / mean of the 1 sigma over the 3 seeds, all |eta| [%], largest over the 7 pT bins (and at 2-5 GeV)\n")
    L.append("| row | z0 | eta | pT | phi | d0 |\n|---|---|---|---|---|---|")
    for arm, sz, s in (("K4c", "16x16", "c"), ("B1", "16x16", "c"), ("K4c", "8x8", "c"), ("B1", "8x8", "c"), ("B1", "64x64", "c"), ("B1", "16x16", "c_ep")):
        v = []
        for p in ("z0", "eta", "pt", "phi", "d0"):
            sp = [100 * np.ptp([sig(t, p, row(arm, sz, sd, s), b) for sd in SEEDS]) / np.mean([sig(t, p, row(arm, sz, sd, s), b) for sd in SEEDS]) for b in BINS]
            v.append(f"{max(sp):.1f} ({sp[0]:.1f})")
        L.append(f"| {arm} + net {s} {sz} | " + " | ".join(v) + " |")


def dsp(n_in, h):
    dims = [n_in, *h]
    return math.ceil((sum(a * b for a, b in zip(dims, dims[1:])) + 2 * h[-1]) * 22 / 108)


def dsp_block():
    L.append("\n### DSP (kf-nn section 6 counting: nets = 5 x ceil(multiplies x 22/108); extra inputs about 91 DSP (kf-nn estimate for set c); fits from kf-improve/cost.md and boxcheap)\n")
    L.append("| pipeline | fit [DSP] | nets, 5 parameters [DSP] | extra inputs [DSP] | total [DSP] |\n|---|---|---|---|---|")
    for lab, fit, n_in, h, ex in (("improved KF (K4c as emulated) + LUT", 360, None, None, 0), ("B1 + LUT", 538, None, None, 0),
                                  ("K4c + net c 8x8 (control)", 360, 70, (8, 8), 91), ("K4c + net c 16x16 (control)", 360, 70, (16, 16), 91),
                                  ("B1 + net c 8x8", 538, 70, (8, 8), 91), ("B1 + net c 16x16", 538, 70, (16, 16), 91), ("B1 + net c_ep 16x16", 538, 76, (16, 16), 91), ("B1 + net c 64x64", 538, 70, (64, 64), 91)):
        nets = 0 if n_in is None else 5 * dsp(n_in, h)
        L.append(f"| {lab} | {fit} | {nets:,} | {ex} | {fit + nets + ex:,} |")


def main():
    for t in ("g17", "pu"):
        for m in ("beam", "free"):
            L.append(f"- {t} {m}: {R[t][m]['notes']}; B1 rows missing for {R[t][m]['info'].get('b1_missing')} base muons; LUT training muons B1 {R[t][m]['info'].get('lut_train_b1')}, K4c {R[t][m]['info'].get('lut_train_k4c')}")
    for sz in ("16x16", "8x8"):
        wtl_block(f"Primary comparisons ({sz}{', declared primary' if sz == '16x16' else ', secondary'})", [
            ("(a) B1 + net vs B1 + LUT", lambda sd, sz=sz: row("B1", sz, sd), lambda sd: "B1 + LUT"),
            ("(b) control K4c + net vs improved KF + LUT", lambda sd, sz=sz: row("K4c", sz, sd), lambda sd: IMPL),
            ("(c) B1 + net vs K4c + net", lambda sd, sz=sz: row("B1", sz, sd), lambda sd, sz=sz: row("K4c", sz, sd)),
            ("(b') control vs improved KF + LUT (nnbox muons)", lambda sd, sz=sz: row("K4c", sz, sd), lambda sd: "improved KF + LUT (nnbox muons)")])
    wtl_block("Secondary: bigger net and EP input", [
        ("B1 + net c 64x64 vs B1 + LUT", lambda sd: row("B1", "64x64", sd), lambda sd: "B1 + LUT"),
        ("B1 + net c_ep 16x16 vs B1 + LUT", lambda sd: row("B1", "16x16", sd, "c_ep"), lambda sd: "B1 + LUT"),
        ("B1 + net c 64x64 vs K4c + net c 16x16", lambda sd: row("B1", "64x64", sd), lambda sd: row("K4c", "16x16", sd))])
    L.append("\n### Baselines and reproduction (bootstrap seed 7 / 8)\n\n| comparison | g17 beam | g17 d0 | pu beam | pu d0 |\n|---|---|---|---|---|")
    for r, f in (("B1 + LUT", IMPL), ("B1 + LUT", "improved KF + LUT (nnbox muons)"), ("Frankenstein c 16x16", IMPL), ("improved KF + LUT (nnbox muons)", IMPL)):
        L.append(f"| {r} vs {f} | " + " | ".join(" / ".join(f3(cnt(t, m, r, f, bs)) for bs in (7, 8)) for t in ("g17", "pu") for m in ("beam", "free")) + " |")
    param_block("(a) B1 + net c 16x16 vs B1 + LUT", lambda sd: row("B1", "16x16", sd), lambda sd: "B1 + LUT")
    param_block("(b) K4c + net c 16x16 vs improved KF + LUT", lambda sd: row("K4c", "16x16", sd), lambda sd: IMPL)
    param_block("(c) B1 + net c 16x16 vs K4c + net c 16x16", lambda sd: row("B1", "16x16", sd), lambda sd: row("K4c", "16x16", sd))
    for t in ("g17", "pu"):
        sigma_block(t)
    for t in ("g17", "pu"):
        change_block(t, "(a) B1 + net c 16x16 vs B1 + LUT", lambda sd: row("B1", "16x16", sd), lambda sd: "B1 + LUT")
        change_block(t, "(b) K4c + net c 16x16 vs improved KF + LUT", lambda sd: row("K4c", "16x16", sd), lambda sd: IMPL)
        change_block(t, "(c) B1 + net c 16x16 vs K4c + net c 16x16", lambda sd: row("B1", "16x16", sd), lambda sd: row("K4c", "16x16", sd))
        change_block(t, "B1 + LUT vs improved KF + LUT", lambda sd: "B1 + LUT", lambda sd: IMPL)
        change_block(t, "B1 + net c 64x64 vs B1 + LUT", lambda sd: row("B1", "64x64", sd), lambda sd: "B1 + LUT")
    for t in ("g17", "pu"):
        spread_block(t)
    dsp_block()
    (HERE / "tables_nnbox.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
