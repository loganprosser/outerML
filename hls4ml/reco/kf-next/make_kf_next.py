"""kf_next.tex tables, straight from the experiments' result files (local, numpy only):
  kn_sigma.tex  1 sigma at 2-5 and >=135 GeV, all |eta|, five parameters, for the reference fits and the best row of each experiment
  kn_wtl.tex    better / tie / worse cells of each experiment's best row against the references (beam 112 cells, d0 28 cells)
  kn_nnbox_*.tex  a correction net on top of B1 (nnbox/): 1 sigma and W/T/L
Every value is read from the json named in ROWS; reference rows come from boxfast's file (identical to the stub harness, as the verifiers checked)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
J = {k: json.load(open(HERE / f)) for k, f in (("bf", "boxfast/results_boxfast_g17.json"), ("box", "box/results_box.json"),
                                               ("tails", "tails/results_tails.json"), ("lin", "linear/results_linear_g17.json"),
                                               ("bc", "boxcheap/results_boxcheap_g17.json"))}
ROWS = [  # (label, file, row, DSP text)
    ("official KF", "bf", "official KF", "79 / 111"),
    ("gigafitter + LUT", "bf", "gigafit + Lorentz + LUT", "265"),
    ("improved KF + LUT", "bf", "improved KF + LUT", "185--308"),
    ("holistic fit + LUT", "bf", "kf-holistic final + test-fitted LUT", "683"),
    ("linear (+1 GN step)", "lin", "linear + weighted step (1 correction) + LUT", "189$^a$"),
    ("tails ($t$ kinks)", "tails", "t5 s.9 + LUT", "--$^b$"),
    ("box (sampled)", "box", "box eps0.1 + LUT", "$\\approx$11,000"),
    ("boxfast (EP + 1 GN)", "bf", "bf ep/tab/both/lut0.25 it1 + LUT", "$\\approx$1,041"),
    ("B1: improved KF + EP", "bc", "B1 K4 RTS + EP table cavity + outside-in pass (primary) + LUT", "538"),
    ("A1: GN, EP, GN", "bc", "A1 GN, EP, GN (primary) + LUT", "710$^c$"),
    ("best possible (L4m)", "bf", "Cramer-Rao limit (L4m)", "--"),
]
PARS = (("pt", "beam", "{:.2f}"), ("z0", "beam", "{:.3f}"), ("phi", "beam", "{:.3f}"), ("eta", "beam", "{:.1f}"), ("d0", "free", "{:.0f}"))


def sig(f, row, p, mode, b):
    return J[f][mode]["sigma"][row][f"{p}|all|{b}"]


L = []
for lab, f, row, dsp in ROWS:
    cells = []
    for p, mode, fm in PARS:
        for b in ("2-5", ">=135"):
            v = sig(f, row, p, mode, b)
            cells.append(fm.format(v) if not (p == "phi" and b == ">=135") else f"{v:.4f}")
    L.append(f"{lab} & {dsp} & " + " & ".join(cells) + r" \\")
    if lab.startswith("holistic") or lab.startswith("A1"):
        L.append(r"\midrule")
(HERE / "kn_sigma.tex").write_text("\n".join(L) + "\n")

REFS = ["improved KF + LUT", "kf-holistic final + test-fitted LUT", "gigafit + Lorentz + LUT", "official KF"]


def wtl(f, row, ref, mode):
    w = J[f][mode]["wtl"].get(f"{row} vs {ref}")
    if w is None:
        return "--"
    c = w.get("count", w)
    fmt = lambda x: f"{float(x):g}"
    return f"{fmt(c['W'])}/{fmt(c['T'])}/{fmt(c['L'])}"


L = []
for lab, f, row, _ in ROWS[4:10]:
    L.append(f"{lab} & " + " & ".join(f"{wtl(f, row, r, 'beam')} & {wtl(f, row, r, 'free')}" for r in REFS) + r" \\")
(HERE / "kn_wtl.tex").write_text("\n".join(L) + "\n")
# nnbox: a correction net on top of B1 (gun17 1 sigma, mean of the 3 net seeds; W/T/L mean over the 3 seeds, bootstrap seed 7)
NB = {t: json.load(open(HERE / f"nnbox/results_nnbox_{t}.json")) for t in ("g17", "pu")}
SEEDS = ("s42", "s1337", "s2024")
COLS = [("improved KF + LUT", None), ("K4c + net c 16x16", 1), ("B1 + LUT", None),
        ("B1 + net c 8x8", 1), ("B1 + net c 16x16", 1), ("B1 + net c 64x64", 1)]


def nsig(row, seeded, p, b):
    m = "free" if p == "d0" else "beam"
    S = NB["g17"][m]["sigma"]
    v = [S[f"{row} {sd}"][f"{p}|all|{b}"] for sd in SEEDS] if seeded else [S[row][f"{p}|all|{b}"]]
    return sum(v) / len(v)


L = []
for p, lab, fm in (("z0", "$z_0$ [mm]", "{:.3f}"), ("eta", "$\\eta$ [$10^{-4}$]", "{:.2f}"), ("pt", "$\\pT$ [\\% of $\\pT$]", "{:.3f}"),
                   ("phi", "$\\phi$ [mrad]", "{:.4f}"), ("d0", "$d_0$ [\\textmu m]", "{:.1f}")):
    for b, bl in (("2-5", "2--5"), ("10-30", "10--30"), (">=135", "$\\geq$135")):
        lim = J["bf"]["free" if p == "d0" else "beam"]["sigma"]["Cramer-Rao limit (L4m)"][f"{p}|all|{b}"]
        L.append(f"{lab if b == '2-5' else ''} & {bl} & " + " & ".join(fm.format(nsig(r, sd, p, b)) for r, sd in COLS)
                 + f" & {fm.format(lim)} \\\\")
    if p != "d0":
        L.append(r"\addlinespace")
(HERE / "kn_nnbox_sigma.tex").write_text("\n".join(L) + "\n")


def nwtl(t, a, b, mode, bs=7):
    W = NB[t][mode]["wtl"]
    c = [W.get(f"{a} {sd} vs {b}{'' if b.endswith('LUT') else ' ' + sd} | b{bs}") for sd in SEEDS] if a != "Frankenstein c 16x16" \
        else [W.get(f"{a} vs {b} | b{bs}")]
    if None in c:
        return "--"
    f = lambda k: f"{sum(x['count'][k] for x in c) / len(c):.1f}".replace(".0", "")
    return f"{f('W')}/{f('T')}/{f('L')}"


WROWS = [("(a) B1 + net 16$\\times$16 vs B1 + LUT", "B1 + net c 16x16", "B1 + LUT"),
         ("\\quad 8$\\times$8", "B1 + net c 8x8", "B1 + LUT"),
         ("\\quad 64$\\times$64", "B1 + net c 64x64", "B1 + LUT"),
         ("(b) control: K4c + net 16$\\times$16 vs improved KF + LUT", "K4c + net c 16x16", "improved KF + LUT"),
         ("\\quad kf-nn's original net", "Frankenstein c 16x16", "improved KF + LUT"),
         ("(c) B1 + net vs K4c + net, both 16$\\times$16", "B1 + net c 16x16", "K4c + net c 16x16")]
L = [f"{lab} & " + " & ".join(nwtl(t, a, b, m) for t in ("g17", "pu") for m in ("beam", "free")) + r" \\" for lab, a, b in WROWS]
(HERE / "kn_nnbox_wtl.tex").write_text("\n".join(L) + "\n")
print(open(HERE / "kn_sigma.tex").read())
print(open(HERE / "kn_wtl.tex").read())
print(open(HERE / "kn_nnbox_sigma.tex").read())
print(open(HERE / "kn_nnbox_wtl.tex").read())
