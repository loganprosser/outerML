"""Step 5 of 'reco final - fall26.pptx', after 'What each net is given' (slide id 289), two slides: every input set tried for the
correction nets on the weighted fit, classic and error-aware, at one size (16x16), test 1 sigma (10-seed mean); and the picks from
the classic inputs against the picks from all inputs (same rule). Sources: reco/reco-wnets/eval_features.json (sets A-O,
report_features.md) and eval_errfeat.json (D_w, E2_w, C_p, B_cov, ALL and the picks; report_errfeat.md).
  python slides_s5b.py BASE OUT            BASE with the two slides inserted after slide id 289
  python slides_s5b.py BASE OUT --only-new only the two slides, to paste into an open deck
"""
import copy
import json
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from PIL import Image

BASE, OUT = sys.argv[1:3]
ONLY_NEW = "--only-new" in sys.argv
HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
WN = HERE.parent / "reco" / "reco-wnets"
assert Path(OUT).name not in subprocess.run(["lsof"], capture_output=True, text=True).stdout, "PowerPoint has the output open"
HEX = lambda h: RGBColor.from_string(h.lstrip("#"))
GREY = HEX("#A6A6A6")
X0, W0 = 0.95, 11.45
prs = Presentation(BASE)
N_OLD = len(prs.slides)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(HERE / "helpers.py").read())  # bullets(), text(), table(), notes()
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
OLD, NEW = (json.loads((WN / f).read_text()) for f in ("eval_features.json", "eval_errfeat.json"))
R = {**OLD["all"], **NEW["all"]}
T5 = ("d0", "z0", "phi", "pt", "eta")
FMT = dict(d0="{:.1f}", z0="{:.3f}", phi="{:.3f}", pt="{:.2f}", eta="{:.2f}")
SIZE = "16x16"
SETS = [("A", "nothing else"), ("B", "+ error sizes + χ²"), ("C", "+ residuals"), ("D", "+ inner-hit fits"),
        ("E2", "+ residuals + inner-hit fits"), ("F", "+ residuals + inner-hit fits + FastFit − fit"),
        ("O", "+ residuals + inner-hit fits, measured from FastFit"),
        ("D_w", "+ inner-hit fits weighted by the hit errors"), ("E2_w", "+ residuals + weighted inner-hit fits"),
        ("C_p", "+ residuals in hit-error units"), ("B_cov", "+ the fit’s own error matrix"),
        ("ALL", "+ all of the above except the FastFit inputs")]
cell = lambda t, s: R[f"{t}|{SIZE}|{s}"]
pct = lambda t, a, b: 100 * (cell(t, b)["test"] / cell(t, a)["test"] - 1)
S5 = "Step 5 · small nets on the weighted fit"


def new(title, note, tag):
    s = prs.slides.add_slide(TITLE_ONLY)
    s.shapes.title.text = title
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(36)
    ns = s.notes_slide
    if ns.notes_text_frame is None:
        for sp in REF_NOTES.iterchildren(qn("p:sp")):
            ns.shapes._spTree.append(copy.deepcopy(sp))
    ns.notes_text_frame.text = note
    text(s, X0, 0.22, W0, 0.4, [(tag, "")], 12, GREY, align=PP_ALIGN.RIGHT)
    return s


rows = [["Net inputs (+ the fit’s 5 parameters)", "d0 [µm]", "z0 [mm]", "φ [mrad]", "pT [% of pT]", "η [10⁻⁴]", "DSPs"],
        ["fit alone, no net"] + [FMT[t].format(OLD["base"][t]["test"]) for t in T5] + [""]]
rows += [[name] + [FMT[t].format(cell(t, s)["test"]) for t in T5] + [str(cell("d0", s)["dsp"])] for s, name in SETS]
s = new("Giving the nets the hit errors: at most 2% better", notes(
    f"1σ resolution of the weighted fit + one {SIZE.replace('x', '×')} correction net per parameter, for each input set tried, all "
    "12,126 test tracks (z0 prompt, the rest displaced), mean prediction of 10 trained copies; best value per column in bold. DSPs: "
    "net + its inputs, on top of the fit. First block: the classic inputs; second block: inputs that use the hit error matrices.",
    "Inner-hit fits (classic): d0 from circles through the 2 and 3 innermost hits (the fit's radius fixed for 2), z0 from a line "
    "through the 2 innermost hits and from the innermost hit with the fit's dip angle. These use exactly as many hits as unknowns, "
    "so the hit errors cannot change them. Weighted inner-hit fits: d0 from the 2 or 3 innermost hits with the fit's radius and centre "
    "direction fixed, z0 the error-weighted mean of the 2 or 3 innermost hits with the fit's dip fixed. Residuals divided by the hit "
    "errors: transverse and z (disk hits: radial) residuals over the hit's projected σ. The fit's error matrix: its 5 σ's and 10 "
    "correlations. Copy-to-copy noise of a difference: about 0.3-0.5%. At 16×16, all of the above vs residuals + inner-hit fits: "
    + ", ".join(f"{t} {pct(t, 'E2', 'ALL'):+.1f}%" for t in T5) + "; weighted vs classic inner-hit fits (with residuals): "
    + ", ".join(f"{t} {pct(t, 'E2', 'E2_w'):+.1f}%" for t in T5) + ". DSPs are multiply counts, not synthesis. "
    "reco/reco-wnets/report_features.md, report_errfeat.md."), S5)
tb = table(s, X0, 1.5, W0, rows, size=13, col_w=[4.45, 1.1, 1.1, 1.15, 1.45, 1.15, 1.05]).table
for j, t in enumerate(T5, 1):  # best per column in bold
    best = min(range(2, len(rows)), key=lambda i: float(rows[i][j]))
    tb.cell(best, j).text_frame.paragraphs[0].runs[0].font.bold = True
    tb.cell(best, j).text_frame.paragraphs[0].runs[0].font.name = "Carlito"
for i in range(len(SETS) - 5 + 2, len(rows)):  # error-aware block: blue first column
    tb.cell(i, 0).text_frame.paragraphs[0].runs[0].font.color.rgb = HEX("#0072B2")
bullets(s, X0, 1.5 + 0.3 * len(rows) + 0.12, W0, [
    "The inner-hit fits use exactly 2 or 3 hits, so the hit errors cannot change them; weighted versions (blue rows use the hit "
    f"errors) are {pct('d0', 'E2', 'E2_w'):.0f}% worse in d0 and φ.",
    f"All error-aware inputs together gain {min(-pct(t, 'E2', 'ALL') for t in T5):.1f}–{max(-pct(t, 'E2', 'ALL') for t in T5):.0f}% in every parameter, for {cell('d0', 'ALL')['dsp']} DSPs against "
    f"{cell('d0', 'E2')['dsp']}.",
    "χ²: the weighted fit’s χ² per degree of freedom (hit residuals weighted by their error matrices; 2 × hits − 5 degrees)."],
    size=15, h=1.0)

# ---------------------------------------------------------------- the picks: cheapest within 1% of the best on holdout tracks
CH = NEW["choice"]
SHORT = dict(A="the fit only", B="+ error sizes + χ²", C="+ residuals", D="+ inner-hit fits", E2="+ residuals + inner-hit fits",
             F="+ residuals + inner-hit fits + FastFit", O="+ FastFit residuals + inner-hit fits", D_w="+ weighted inner-hit fits",
             E2_w="+ residuals + weighted inner-hit fits", C_p="+ residuals in hit-error units", B_cov="+ the fit’s error matrix",
             ALL="+ all except FastFit")
UNIT = dict(d0="µm", z0="mm", phi="mrad", pt="% of pT", eta="10⁻⁴")
SYM = dict(d0="d0", z0="z0", phi="φ", pt="pT", eta="η")
o = {t: CH[t]["old_chosen"] for t in T5}
n = {t: CH[t]["chosen"] for t in T5}
chg = lambda t, k: 100 * (n[t][k] / o[t][k] - 1)
lbl = lambda c: f"{SHORT[c['set']]} ({c['size'].replace('x', '×')})"
cost_o, cost_n = sum(o[t]["dsp"] for t in T5), sum(n[t]["dsp"] for t in T5)
gains = [-chg(t, "test") for t in T5]
rows = [["Parameter", "Current inputs (size)", "1σ", "DSPs", "Picked from all inputs", "1σ", "DSPs", "1σ change"]]
rows += [[f"{SYM[t]} [{UNIT[t]}]", lbl(o[t]), FMT[t].format(o[t]["test"]), str(o[t]["dsp"]), lbl(n[t]), FMT[t].format(n[t]["test"]),
          str(n[t]["dsp"]), f"{chg(t, 'test'):+.1f}%".replace("-", "−")] for t in T5]
rows.append(["Total", "", "", f"{cost_o:,}", "", "", f"{cost_n:,}", ""])
s = new(f"All inputs: up to {max(gains):.0f}% better for {cost_n / cost_o:.1f}× the DSPs", notes(
    "Per parameter: the net picked from the classic inputs (current, on the earlier slides) and the net picked from all inputs, "
    "classic and error-aware, with the same rule: the cheapest input set and size whose holdout 1σ is within 1% of the best. 1σ on "
    "all 12,126 test tracks, mean prediction of 10 trained copies; DSPs: net + inputs.",
    "Holdout 1σ current → new: " + "; ".join(f"{SYM[t]} {o[t]['hold']:.4g} → {n[t]['hold']:.4g} ({chg(t, 'hold'):+.1f}%)" for t in T5)
    + ". Test: " + "; ".join(f"{SYM[t]} {chg(t, 'test'):+.1f}%" for t in T5) + ". pT is better on holdout but worse on test: the "
    "difference is within the copy-to-copy noise. DSPs are multiply counts, not synthesis. reco/reco-wnets/report_errfeat.md."), S5)
table(s, X0, 1.6, W0, rows, size=14, col_w=[1.3, 2.95, 0.85, 0.75, 2.95, 0.85, 0.75, 1.05])
bullets(s, X0, 1.6 + 0.3 * len(rows) + 0.35, W0, [
    f"The error-aware inputs win on holdout for every parameter, but by only {min(-chg(t, 'hold') for t in T5):.1f}–"
    f"{max(-chg(t, 'hold') for t in T5):.0f}%, and each new pick is a 16×16 net.",
    f"The current picks stay: {cost_o:,} DSPs against {cost_n:,}."], size=17, h=1.0)

if ONLY_NEW:  # keep only the new slides
    for sld in list(prs.slides._sldIdLst)[:N_OLD]:
        prs.part.drop_rel(sld.rId)
        prs.slides._sldIdLst.remove(sld)
else:  # move them right after 'What each net is given' (slide id 289)
    lst = prs.slides._sldIdLst
    at = [x.id for x in lst].index(289)
    for k, el in enumerate(list(lst)[N_OLD:]):
        lst.remove(el)
        lst.insert(at + 1 + k, el)
prs.save(OUT)
print("saved", len(prs.slides), "slides to", OUT, {t: (round(pct(t, "E2", "ALL"), 2), round(pct(t, "E2", "E2_w"), 2)) for t in T5})
