"""Steps 5-7 of 'reco final - fall26.pptx', appended after the step-4 slides (last id 287):
  5  small nets on the weighted fit: bars (bars_wnet.png), what each net is given (table), 1 sigma vs |eta| and pT per parameter (ov4_*)
  6  small additions on top of the fit (table; sources below)
  7  our fit against the official L1 Kalman filter on the same stubs (kf_plot.py: kf_compare.png)
Reads BASE, writes OUT; never a deck PowerPoint has open (checked with lsof).
Run:  python slides_s5.py "<base>.pptx" "<out>.pptx"   (from reco-final; helpers.py beside it)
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
HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
assert Path(OUT).name not in subprocess.run(["lsof"], capture_output=True, text=True).stdout, "PowerPoint has the output open"
HEX = lambda h: RGBColor.from_string(h.lstrip("#"))
BLUE, PINK, GREY, DARK = HEX("#0072B2"), HEX("#CC79A7"), HEX("#A6A6A6"), HEX("#404040")
X0, W0 = 0.95, 11.45
prs = Presentation(BASE)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(HERE / "helpers.py").read())  # figure(), pic(), bullets(), text(), table(), notes()
assert [s.slide_id for s in prs.slides][-1] == 287, "the deck changed: check where steps 5-7 go"
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
N = json.loads((PLOTS / "numbers.json").read_text())
T, OV = N["table"], N["overlay"]
META = json.loads(str(__import__("numpy").load(HERE / "data" / "w_nets_opt.npz")["meta"]))
KF = json.loads((PLOTS / "kf_compare.json").read_text())
SC = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)
T5 = ("d0", "z0", "phi", "pt", "eta")
SYM = dict(d0=("d0", " µm", "{:.0f}"), z0=("z0", " mm", "{:.3g}"), phi=("φ", " mrad", "{:.3g}"), pt=("pT", "%", "{:.3g}"),
           eta=("η", "×10⁻⁴", "{:.3g}"))
v = lambda m, t, g="all": SC[t] * T[m][t][g]
f = lambda t, x: SYM[t][2].format(x)
fb = lambda t, x: f"{x:.1f}" if t == "d0" else f(t, x)  # barrel d0 values differ by < 1 um
gain = lambda t: 100 * (1 - v("wn_reco", t) / v("w_reco", t))
INPUTS = dict(B="error sizes + χ²", C="error sizes + χ² + residuals", E2="error sizes + χ² + residuals + inner-hit fits")


def new(title, note, tag):
    """a Title Only slide with its notes page (this deck's notes master has no placeholders: copy slide 270's) and the step tag"""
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


# ---------------------------------------------------------------- step 5: small nets on the weighted fit
S5 = "Step 5 · small nets on the weighted fit"
dsp = sum(META[t]["dsp_total"] for t in T5)
s = new(f"Small nets on the weighted fit: −{min(gain(t) for t in T5):.0f}% to −{max(gain(t) for t in T5):.0f}%", notes(
    "1σ resolution of the nets retrained on reco hits (FastFit inputs), the error-weighted fit, and the weighted fit + a small "
    "correction net per parameter; same reco hits, same 12,126 test tracks; all tracks and barrel. Above each panel: the change from "
    "the nets on the fit.",
    "Nets: one per parameter, value + σ, fixed point, trained on displaced copies, the mean of 10 trained copies; input set and size "
    "picked on holdout tracks as the cheapest within 1% of the best (reco/reco-wnets/report_features.md). All (barrel): "
    + "; ".join(f"{SYM[t][0]} {f(t, v('w_reco', t))} → {f(t, v('wn_reco', t))} ({f(t, v('w_reco', t, 'barrel'))} → "
                f"{f(t, v('wn_reco', t, 'barrel'))})" for t in T5) + f". {dsp} DSPs for the five nets and their inputs, on top of the "
    f"fit's {META['d0']['w_fit_dsp_common']} (multiply counts, not synthesis)."), S5)
figure(s, "bars_wnet.png", "Cheap inputs only: d0 −{:.0f}%, φ −{:.0f}%, pT −{:.0f}%, z0 −{:.0f}%, η −{:.0f}%; {} DSPs on top of the "
       "fit's {}.".format(*(gain(t) for t in ("d0", "phi", "pt", "z0", "eta")), dsp, META["d0"]["w_fit_dsp_common"]),
       w=11.45, y=1.55, size=17)

s = new("What each net is given", notes(
    "Per parameter: the net's size, its inputs on top of the weighted fit's 5 parameters, the FPGA cost of net + inputs, and the "
    "1σ resolution of the fit alone and with the net (all test tracks).",
    "Error sizes: each hit's long error axis (pixel 0.42 mm, strip 1.45 cm). χ²: the weighted fit's χ²/ndf. Residuals: each hit's "
    "distance from the weighted fit's circle and from its z line. Inner-hit fits: d0 from circles through the 2 and 3 innermost "
    "hits, z0 from a line through the 2 innermost hits and from the innermost hit with the fit's dip angle, all measured against "
    "the weighted fit. Measured from FastFit instead, the residuals give no z0 or η gain (z0 1.638 mm, η 21.87). Inputs from a "
    "second fit with scattering are not needed: these match or beat them. Within about 1-2% the input sets are inside the "
    "copy-to-copy noise; the d0 4×4 pick follows from the cheapest-within-1% rule."), S5)
rows = [["Parameter", "Net", "Inputs (+ the fit's 5 parameters)", "DSPs", "1σ: fit → fit + net"]]
for t in T5:
    m = META[t]
    rows.append([SYM[t][0], m["size"].replace("x", "×"), INPUTS[m["inputs"]], str(m["dsp_total"]),
                 f"{f(t, v('w_reco', t))} → {f(t, v('wn_reco', t))}{SYM[t][1] if t != 'pt' else '% of pT'}"])
rows.append(["Total", "", "", str(dsp), ""])
table(s, X0, 1.75, W0, rows, size=16, col_w=[1.5, 1.0, 4.45, 1.1, 3.4])
bullets(s, X0, 4.35, W0, ["Inputs measured from the weighted fit, not FastFit: measured from FastFit, the residuals give no z0 or η gain.",
                          "Each net: the cheapest input set and size within 1% of the best, picked on holdout tracks."], size=17, h=1.0)

for t in T5:
    sym, unit, _ = SYM[t]
    e = {m: dict(map(tuple, OV[t][m]["eta"])) for m in ("w_reco", "wn_reco")}
    nb = sum(e["wn_reco"][b] < e["w_reco"][b] for b in e["w_reco"])
    npt = sum(a < b for a, b in zip(OV[t]["wn_reco"]["pt"], OV[t]["w_reco"]["pt"]))
    u = unit if t != "pt" else "% of pT"
    s = new(f"{sym}: fit + net {f(t, v('wn_reco', t))}{unit}, fit alone {f(t, v('w_reco', t))}", notes(
        f"1σ resolution of {sym} against the true |η| (all pT, 0.2 bins) and the true pT group (all |η|): nets retrained on reco hits "
        "(pink), the weighted fit (green), the weighted fit + its net (orange); same reco hits and test tracks, log scale.",
        f"Net: {META[t]['size']}, inputs {INPUTS[META[t]['inputs']]}, {META[t]['dsp_total']} DSPs. All: {f(t, v('wn_reco', t))} vs "
        f"{f(t, v('w_reco', t))} ({u}); barrel {f(t, v('wn_reco', t, 'barrel'))} vs {f(t, v('w_reco', t, 'barrel'))}; |η| ≥ 0.9 "
        f"{f(t, v('wn_reco', t, 'endcap'))} vs {f(t, v('w_reco', t, 'endcap'))}. Per pT group, fit + net: "
        + ", ".join(f"{x:.3g}" for x in OV[t]["wn_reco"]["pt"]) + "; fit: " + ", ".join(f"{x:.3g}" for x in OV[t]["w_reco"]["pt"]) + "."), S5)
    figure(s, f"ov4_{t}.png", f"Below the fit alone in {nb} of {len(e['w_reco'])} |η| bins and {npt} of 5 pT groups ({gain(t):.0f}% "
           f"over all tracks); barrel {fb(t, v('wn_reco', t, 'barrel'))} against {fb(t, v('w_reco', t, 'barrel'))} {u.strip()}.",
           w=11.2, y=1.45, size=16)

# ---------------------------------------------------------------- step 6: small additions
S6 = "Step 6 · small additions on top of the fit"
BV = json.loads((HERE.parent / "reco" / "best_vs_sim.json").read_text())["disp"]["param"]
row = lambda name, d0, z0, pt, cost: [name, f"{d0:.1f}" if d0 < 100 else f"{d0:.0f}", f"{z0:.2f}", f"{pt:.2f}", cost]
CLS = (94.85, 1.435, 2.298)  # reco/reco-hitmodel/README.md: class errors, FPGA view (stated errors on the same tracks: 97.1, 1.454, 2.340)
OVL, BOX = (139.02, 1.483, 3.538), (138.67, 1.468, 3.543)  # reco/reco-overlap/report.md, reco/reco-edges/report.md (variant 3a)
rows = [["Addition (cumulative)", "d0 [µm]", "z0 [mm]", "pT [% of pT]", "FPGA cost"],
        row("weighted fit, lower sensor", v("w_reco", "d0"), v("w_reco", "z0"), v("w_reco", "pt"), "~390 DSPs"),
        row("+ the module's second sensor", BV["d0"]["reco_all_by_variant"]["W2 first"], 1e-3 * BV["z0"]["reco_all_by_variant"]["W2 first"],
            BV["pt"]["reco_all_by_variant"]["W2 first"], "~760 DSPs in all"),
        row("+ drop the worst hit, refit", BV["d0"]["reco_all_by_variant"]["R2 first"], 1e-3 * BV["z0"]["reco_all_by_variant"]["R2 first"],
            BV["pt"]["reco_all_by_variant"]["R2 first"], "~1,140 DSPs in all"),
        row("+ best cluster where a hit left several", BV["d0"]["reco_all_by_variant"]["R2 chosen"],
            1e-3 * BV["z0"]["reco_all_by_variant"]["R2 chosen"], BV["pt"]["reco_all_by_variant"]["R2 chosen"], "needs the candidates"),
        row("+ bias lookup table", BV["d0"]["reco_all_by_variant"]["R2 chosen + LUT"], 1e-3 * BV["z0"]["reco_all_by_variant"]["R2 chosen + LUT"],
            BV["pt"]["reco_all_by_variant"]["R2 chosen + LUT"], "0 DSPs"),
        row("+ hit errors by cluster width", *CLS, "0 DSPs (27 entries)"),
        ["Separately, on the plain weighted fit", "", "", "", ""],
        row("+ overlap hits as extra points", *OVL, "2nd stub per layer"),
        row("+ overlap strips as boxes", *BOX, "a few adds")]
s = new("Small additions on top of the fit", notes(
    "Classical additions to the weighted fit, each on top of the row above (first block), and two tested separately on the plain "
    "weighted fit (second block); 1σ resolution on the same 12,126 test tracks (d0, pT displaced; z0 prompt).",
    "Second sensor: both sensors of each module in the fit (reco-study extras). Drop the worst hit: refit without the hit whose "
    "removal lowers χ² most, if by more than 11 (removes wrong clusters here; on the official stubs it hurt, because it drops good "
    "hits that only look bad from multiple scattering: judge it with a scattering-aware χ²). Best cluster: where the hit's particle "
    "left several clusters, keep the one the fit prefers (the candidates come from truth matching in this sample). Lookup table: the "
    "median bias per charge × |η| × |curvature| bin, 0 DSPs. Cluster-width errors: a 27-entry table of measured errors for 1- and "
    "2-strip clusters instead of pitch/√12 (reco-hitmodel; stated errors on the same tracks 97.1 µm, 1.454 mm, 2.340%). Overlap "
    "hits: the second hit where neighbouring modules overlap, on 56% of test tracks (reco-overlap). Boxes: replace an overlapping "
    "strip pair by the intersection of the two strips (reco-edges); valid in simulation, but small, because the pixel hits set z0. "
    "Costs are multiply counts for the fit (reco-study/lin.json), not synthesis."), S6)
table(s, X0, 1.6, W0, rows, size=15, col_w=[4.6, 1.3, 1.3, 1.65, 2.6])
for i, r in enumerate(rows):
    if r[0].startswith("Separately"):  # a sub-heading row, not a data row
        cell = s.shapes[-1].table.cell(i, 0)
        cell.text_frame.paragraphs[0].runs[0].font.italic = True

# ---------------------------------------------------------------- step 7: against the L1 Kalman filter
S7 = "Step 7 · the L1 Kalman filters"
k = lambda t, row, i: KF[t][row][i]
s = new("Same stubs: our fit against both L1 Kalman filters", notes(
    "1σ resolution per true-pT bin of the official L1 tracks from both Kalman filters and of our weighted fit, without and with "
    "multiple scattering, all fitting the SAME official stubs of the same ~40,000 muons (CMSSW_17_0_0, D121 geometry, flat pT "
    "2-200 GeV, no pileup). z0, φ, pT, η: prompt 4-parameter tracks, on the muons common to all four; d0: the extended 5-parameter "
    "tracks (the firmware emulation has no d0).",
    "Default Kalman filter: the collection of the standard L1TrackTrigger sequence (Configuration/StandardSequences/"
    "L1TrackTrigger_cff.py), hybrid tracklet + the floating-point TMTT Kalman filter inside L1FPGATrackProducer; this is what CMS "
    "uses for its L1 physics numbers. Bit-accurate firmware Kalman filter: the HYBRID_NEWKF chain (tracklet with Fakefit, then TM, "
    "DR, KF, TQ, TFP; L1TrackNtupleMaker_cfg.py), 4-parameter only (Setup_cfi.py:177). It is the weaker of the two: pT 9.35% vs "
    "4.93% above 135 GeV, z0 about 2.3 mm at all pT with a +0.20 mm bias. Not from integer arithmetic (the same chain in double "
    "precision gives the same); it keeps fewer stubs per track (5.13 vs 5.74) and weights each stub by (2·dφ)² and (2·dz)² with no "
    "scattering term (TrackFindingTracklet/src/State.cc); the pT and φ cause is not fully isolated. Efficiency 0.990 (firmware) vs "
    "0.987 (default). Ours: the hit-error-weighted fit with the matched offline hit's error matrix at the stub positions, with and "
    "without scattering kinks (radiation length approximated by two values). reco/kf-compare/report.md, reco/kf-firmware/report.md."), S7)
figure(s, "kf_compare.png", "With scattering, ours beats both filters in z0 and η at every pT, and in φ and pT above 30 GeV; below "
       "10 GeV both filters are better in pT. The firmware filter is the weaker one (pT above 135 GeV: 9.35%, default 4.93%, ours 4.38%).",
       w=11.45, y=1.5, size=16)
prs.save(OUT)
print("saved", len(prs.slides), "slides to", OUT)
