"""Build 'we need the hits - fall26.pptx' in the layout of the last two decks ('d0 vs η - fall26.pptx' is the template: same
theme, fonts, slide size; its slides are dropped; tables, bullets and plots as in hls4ml/deck/build_deck.py). One point per
slide: the title says it, one figure shows it, one or two lines back it up, a 'How to read' box says what the axes and
colours are; the speaker notes say in depth what the plot shows, then give the numbers. Slide 3 defines the core width, slides 4-5 the nets, inputs
and data that every later slide refers to.
Plots and every quoted number come from make_plots.py (plots/numbers.json).

Needs python-pptx (not in the project venvs):
  python3 -m venv /tmp/pptxenv && /tmp/pptxenv/bin/pip install python-pptx
  /tmp/pptxenv/bin/python hls4ml/hits-deck/build_deck.py      # from outerML
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from PIL import Image

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
TEMPLATE = Path.home() / "Library/CloudStorage/OneDrive-Personal/d0 vs η - fall26.pptx"
OUT = HERE / "we need the hits - fall26.pptx"
N = json.loads((PLOTS / "numbers.json").read_text())
HS_R = json.loads((HERE.parent / "hits-signal" / "tables" / "results.json").read_text())
BOOT, HS = HS_R["boot"], HS_R["results"]
HEX = lambda h: RGBColor.from_string(h.lstrip("#"))
BLUE, PINK, GREY, DARK, RED = HEX("#0072B2"), HEX("#CC79A7"), HEX("#A6A6A6"), HEX("#404040"), HEX("#D55E00")

prs = Presentation(TEMPLATE)
for sld in list(prs.slides._sldIdLst):  # keep theme/master/layouts, drop the old slides
    prs.part.drop_rel(sld.rId)
    prs.slides._sldIdLst.remove(sld)
TITLE, TITLE_ONLY = prs.slide_layouts[0], prs.slide_layouts[5]
X0, W0 = 0.95, 11.45  # content column, aligned with the title placeholder


def pic(slide, name, x, y, w):
    slide.shapes.add_picture(str(PLOTS / name), Inches(x), Inches(y), width=Inches(w))


def runs(p, parts, size, color=None):
    """parts: str or list of (text, style) with style in {'', 'i', 'b'}"""
    for text, style in ([(parts, "")] if isinstance(parts, str) else parts):
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.italic = "i" in style.split() or None
        r.font.bold = "b" in style.split() or None
        if color is not None:
            r.font.color.rgb = color


def bullets(slide, x, y, w, items, size=18, gap=False, h=1.0):
    """Text box with Arial '•' bullets (as in the earlier decks)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    paras = []
    for i, item in enumerate(items):
        paras.append(item)
        if gap and i < len(items) - 1:
            paras.append(None)
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", "285750")
        pPr.set("indent", "-285750")
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        p.space_after = Pt(4)
        if item is not None:
            runs(p, item, size)
        else:
            p.add_run().font.size = Pt(size)
    return tb


def text(slide, x, y, w, h, parts, size, color=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, line in enumerate(parts if isinstance(parts, list) and parts and isinstance(parts[0], list) else [parts]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs(p, line, size, color)
    return tb


def table(slide, x, y, w, rows, size=14, col_w=None, header_rows=1):
    """Black header row (bold white), grey/white banding, thin black grid, Carlito: the earlier decks' tables."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.3 * len(rows)))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for k in ("firstRow", "bandRow"):
        tblPr.set(k, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is None:
        style = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(style)
    style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # 'No Style, Table Grid'
    if col_w:
        for c, cw in zip(tbl.columns, col_w):
            c.width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Emu(int(Inches(0.3)))
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_top = cell.margin_bottom = Emu(18000)
            cell.margin_left = cell.margin_right = Emu(54000)
            cell.fill.solid()
            head = i < header_rows
            cell.fill.fore_color.rgb = RGBColor(0, 0, 0) if head else RGBColor(0xD9, 0xD9, 0xD9) if (i - header_rows) % 2 == 0 \
                else RGBColor(255, 255, 255)
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.name = "Carlito"
            r.font.bold = head or (str(row[0]) == "Total") or None
            r.font.color.rgb = RGBColor(255, 255, 255) if head else RGBColor(0, 0, 0)
    return shape


def box(slide, x, y, w, h, parts, fill, size=16, color=RGBColor(255, 255, 255)):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(parts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        runs(p, line, size, color)
    return s


def arrow(slide, x, y, w=0.55, h=0.45):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = GREY
    s.line.fill.background()
    s.shadow.inherit = False


def slide(title, notes):
    s = prs.slides.add_slide(TITLE_ONLY)
    s.shapes.title.text = title
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(36)
    s.notes_slide.notes_text_frame.text = notes
    return s


def callout(s, x, y, w, big, label, color, big_size=40):
    text(s, x, y, w, 0.9, [(big, "b")], big_size, color)
    text(s, x, y + 0.95, w, 1.2, label, 16, DARK)


LIGHT = HEX("#F2F2F2")


def notes(plot, numbers):
    """speaker notes: what the plot (or slide) shows, then the numbers and details behind it"""
    return f"WHAT THE SLIDE SHOWS. {plot}\n\nNUMBERS AND DETAILS. {numbers}"


def howto(s, how, y=6.22, h=1.08, x=X0, w=W0, size=13.5, label="How to read: ", extra=None):
    """'How to read' panel at the bottom: what the axes, colours and bars of the plot are (label, extra: a definitions box)"""
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid()
    b.fill.fore_color.rgb = LIGHT
    b.line.fill.background()
    b.shadow.inherit = False
    b.adjustments[0] = 0.12
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    runs(tf.paragraphs[0], [(label, "b"), (how, "")], size, DARK)
    if extra:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(6)
        runs(p, extra, size - 2, DARK)


def figure(s, name, takeaway, how, w=10.0, y=1.55, size=18):
    """the standard plot slide: plot centred in the content column, the takeaway right under it, 'How to read' at the bottom"""
    with Image.open(PLOTS / name) as im:
        h = w * im.height / im.width
    pic(s, name, X0 + (W0 - w) / 2, y, w)
    bullets(s, X0, y + h + 0.06, W0, [takeaway], size=size, h=0.7)
    howto(s, how)


f1 = lambda v: f"{v:.1f}"
FC = N["fc"]
D0, Z0 = FC["chosen"]["16x16|d0|ff_cl"], FC["chosen"]["8x8|z0|ff_cl"]
FFd, FFz = FC["ref"]["disp"]["d0"], FC["ref"]["prompt"]["z0"]
CLd, CLz = FC["ref"]["disp"]["d0_classic"], FC["ref"]["prompt"]["z0_classic"]
F = N["fair"]
O, CH = N["other"], N["other_choice"]
CL_DSP, OFF_DSP = 6, 5  # inner-hit fits (fpga-config/analysis.py CL_DSP), per-hit offsets (features_cost.py)
TOTAL_DSP = D0["dsp"] + Z0["dsp"] + sum(O[t][CH[t]]["dsp"] for t in CH) + CL_DSP + OFF_DSP

# ---------------------------------------------------------------- 1. title
s = prs.slides.add_slide(TITLE)
s.shapes.title.text = "We need the hits"
s.placeholders[1].text = "small NNs for the track parameters on the FPGA: what we had wrong, what the hits add, and what to build"
s.notes_slide.notes_text_frame.text = ("Three studies since the last deck: hits-signal (equal-size nets with and without hits), split-vs-3d (fit "
                                       "method), fpga-config (FPGA-sized nets, then bigger nets, more data and BDTs). All on "
                                       "filtered_particles_noEta.csv truth hits, 12,126 test tracks. Slide 3 defines the core width, slides 4 and 5 the nets, inputs and data.")

# ---------------------------------------------------------------- 2. bottom line
s = slide(f"d0 {100 * (1 - D0['disp_fixq']['core'] / FFd['core']):.0f}% and z0 {100 * (1 - Z0['prompt_fixq']['core'] / FFz['core']):.0f}% better than FastFit",
          notes("Headline results. Left and centre: the core width of the d0 and z0 residuals for FastFit and for FastFit corrected by "
                "the neural network (NN), all η, with the barrel below. Right: the total DSP cost of the five NNs and their input features. "
                "The core width is half the 16th-84th percentile range of the residual (estimate − true value) over the test tracks, and "
                "equals σ for a Gaussian. For FastFit d0 on the displaced test sample the two percentiles are −50.9 and +51.2 µm, giving "
                "51.1 µm. It is insensitive to the non-Gaussian tails: about 10% of tracks lie more than three core widths from the median, "
                "mainly low-pT tracks with large multiple scattering, and they raise the FastFit d0 RMS to 178 µm. It is also independent of "
                "a constant offset: FastFit z0 residuals are centred at +196 µm and the NN-corrected ones at 0; 112 → 74 µm is the reduction "
                "in width. Barrel: |η| < 0.9; the all-η value is dominated by the forward region.",
                "Core width = half the 16-84% spread of the error (slide 3). d0 on the displaced (flat ±2 mm) test tracks, z0 on the prompt test "
                "tracks. Fixed point 18/18/20 bit, round-to-nearest. DSP = multiplies per track × 22 tracks / 108 clocks (240 MHz, TMUX 18); "
                "no synthesis yet. The inner-hit fits are counted as 6 DSP (about 30 multiplies, so 6-7). Percentages: 1 − new/FastFit core width."))
callout(s, X0, 2.0, 3.8, f"{FFd['core']:.0f} → {D0['disp_fixq']['core']:.0f} µm",
        [("d0 core width, all η: FastFit → NN", "b")], BLUE)
text(s, X0, 3.4, 3.5, 1.0, f"barrel {f1(FFd['core_barrel'])} → {f1(D0['disp_fixq']['core_barrel'])} µm", 16, DARK)
callout(s, X0 + 3.85, 2.0, 3.8, f"{FFz['core']:.0f} → {Z0['prompt_fixq']['core']:.0f} µm",
        [("z0 core width, all η: FastFit → NN", "b")], BLUE)
text(s, X0 + 3.85, 3.4, 3.5, 1.0, f"barrel {f1(FFz['core_barrel'])} → {f1(Z0['prompt_fixq']['core_barrel'])} µm", 16, DARK)
callout(s, X0 + 7.7, 2.0, 3.8, f"{TOTAL_DSP} DSP", [("five NNs and their inputs", "b")], BLUE)
text(s, X0 + 7.7, 3.4, 3.5, 1.0, f"{100 * TOTAL_DSP / 12288:.1f}% of one VU13P, fixed point", 16, DARK)
howto(s, "half the 16th-84th percentile range of the residual (estimate − true value) over the 12,126 test tracks. Equal to σ for a "
         "Gaussian; unlike the RMS, insensitive to non-Gaussian tails.", y=4.55, h=1.55, size=17, label="Core width: ",
      extra="d0: displaced test sample (true d0 uniform in ±2 mm). z0: prompt test sample. Barrel: |η| < 0.9. DSP: FPGA multiplier "
            "block (12,288 per VU13P).")

# ---------------------------------------------------------------- 3. core width
CW = N["core_width_demo"]
s = slide("Core width: the spread of the central 68%", notes(
    "Both panels: histogram of the d0 residual (FastFit d0 minus true d0) for the 12,126 displaced test tracks. Left, linear scale over "
    "±250 µm: the shaded band runs from the 16th to the 84th percentile of the residuals and holds the central 68% of tracks; the core "
    "width is half its width. Right, log scale over ±2 mm: the same residuals, showing the non-Gaussian tails; the dotted lines mark "
    "± the RMS.",
    f"Definition: core width = (P84.13 − P15.87) / 2 of the residual distribution. P15.87 and P84.13 are the −1σ and +1σ points of a "
    f"Gaussian, so for a Gaussian the core width equals σ. FastFit d0, displaced test sample: P15.87 = {CW['q16']:.1f} µm, P84.13 = "
    f"{CW['q84']:+.1f} µm, core width {CW['core']:.1f} µm; {100 * CW['inside']:.1f}% of tracks lie inside the band. The distribution is not "
    f"Gaussian: {100 * CW['tail_3core']:.0f}% of tracks lie more than 3 core widths from the median (mainly low-pT tracks with large "
    f"multiple scattering, and forward tracks), and they raise the RMS to {CW['rms']:.0f} µm. The core width is therefore a robust measure "
    "of the typical resolution: insensitive to the tails and to a constant offset (the bias is quoted separately, as the median). Every "
    "core width in this talk is computed this way, per parameter and per sample (all η, or barrel |η| < 0.9); for the nets it is the "
    "mean over 3 seeds. Slide 2's 51 → 36 µm means this band narrows from about ±51 µm to about ±36 µm."))
figure(s, "p00_core_width.png",
       f"Core width = half the 16th-84th percentile range of the residuals: {CW['core']:.1f} µm for FastFit d0. Equal to σ for a Gaussian; "
       f"the {100 * CW['tail_3core']:.0f}% of tracks in the tails raise the RMS to {CW['rms']:.0f} µm but do not affect it",
       "histogram of FastFit d0 − true d0 for the 12,126 displaced test tracks. Left (linear): the shaded band holds the central 68% of "
       "tracks, between the 16th and 84th percentiles; the core width is half its width. Right (log, ±2 mm): the same residuals with "
       "their tails; dotted: ± the RMS.", size=16)

# ---------------------------------------------------------------- 4. the model
s = slide("The nets: one recipe for all the new nets", notes(
    "Not a plot: the definition every later slide refers to when it says 'the same net'. Top: the shape of every net. Table: the "
    "settings of the three model families used in the talk. The one exception is the orange bar of slide 9, a net from the earlier "
    "study with its own recipe (Adam, cosine schedule, batch 256).",
    "Every net is a fully connected network (a multilayer perceptron) with two hidden layers of ReLU units and two outputs per "
    "track: mu, the estimate, and log sigma², its uncertainty. Training minimises the Gaussian negative log-likelihood "
    "½[log sigma² + (y − mu)²/sigma²]: mu is fitted to the target y, sigma to the size of each track's typical error, so tracks that "
    "are hard to measure get a large sigma and pull less on mu. Inputs are standardised (mean 0, sd 1 on the training sample). The "
    "correction targets (z0, φ, pT, η) are scaled robustly (median and 1.4826 × the median absolute deviation) and clipped at 60-75 "
    "such widths (FastFit has rare outliers, e.g. z0 off by 2 m); d0, predicted directly, is scaled by its mean and sd and not clipped. "
    "AdamW, weight decay 1e-5; the one-cycle schedule starts at 1/25 of the peak learning rate, warms up to the peak over the first 5% "
    "of steps, then anneals to 1/25,000 of the peak. Every 2,000 steps the loss on the 4,850 "
    "holdout tracks is evaluated and the best step is kept. For every configuration 3 peak learning rates (3e-3, 1e-3, 3e-4) × 3 "
    "seeds (42, 1337, 2024) are trained, all at once on the GPU; the learning rate with the best mean holdout loss is used and the "
    "slides show the mean of its 3 seeds. Study nets: 256×128, trained to answer 'do the hits help at all?' at a size where capacity "
    "is not the limit (6,988-8,553 DSPs for 5-35 inputs, 57-70% of the chip: they do not fit). FPGA nets: the same recipe at 4×4 "
    "to 128×128, 300k steps; the nets added for the size and data scans (φ, pT, η from 32×32 up, the 64×64 d0 and z0 nets with "
    "inner-hit fits, all 128×128 and the 25%/50% nets) ran 200k steps, which does not limit them (they reach their best holdout loss "
    "at a median 13-36% of the run, as the 300k runs of the same sizes do). After training, "
    "every multiply is emulated in fixed point (ap_fixed, round to nearest, saturate) with the integer bits chosen on the holdout. "
    "BDTs: XGBoost, histogram method, absolute-error loss (best of four losses in a pilot), started from the median; inputs cast to "
    "18-bit fixed point per input, leaf scores rounded to 20 bits. Their LUT estimate per tree: 2^depth − 1 comparators (~9 LUTs "
    "each at 18 bits), a leaf multiplexer (~6 LUTs per node) and an adder (18 LUTs); conifer's published synthesis is 1.2-1.4× lower."))
yb, hb = 1.6, 0.9
box(s, X0, yb, 2.7, hb, [[("inputs", "b")], "5 to 35 numbers (slide 5)"], GREY, 14, RGBColor(0, 0, 0))
arrow(s, X0 + 2.78, yb + 0.23, 0.42, 0.42)
box(s, X0 + 3.28, yb, 2.05, hb, [[("hidden layer 1", "b")], "h₁ ReLU units"], DARK, 14)
arrow(s, X0 + 5.41, yb + 0.23, 0.42, 0.42)
box(s, X0 + 5.91, yb, 2.05, hb, [[("hidden layer 2", "b")], "h₂ ReLU units"], DARK, 14)
arrow(s, X0 + 8.04, yb + 0.23, 0.42, 0.42)
box(s, X0 + 8.54, yb, 2.91, hb, [[("μ: the estimate", "b")], "log σ²: its uncertainty"], BLUE, 14)
table(s, X0, 2.78, W0, [
    ["", "study nets (slides 6-8, 10-13)", "FPGA nets (slides 2, 9, 16-24)", "BDTs (slide 23)"],
    ["size", "h₁ × h₂ = 256 × 128", "8 × 8 or 16 × 16 (scans: 4 × 4 to 128 × 128)", "10 to 400 trees of depth 3 to 8, summed"],
    ["output", "μ and σ; one net per parameter (here d0)", "μ and σ; one net per parameter", "the estimate only (no σ)"],
    ["loss", "Gaussian NLL: ½ [log σ² + (y − μ)² / σ²]", "same", "absolute error |y − estimate|"],
    ["training", "AdamW, one-cycle learning rate, 400k steps of 512 tracks", "same, 300k steps (200k for some scan nets, see notes)",
     "gradient boosting, learning rate 0.1 or 0.3"],
    ["choices", "learning rate 3e-3 / 1e-3 / 3e-4 and checkpoint by holdout loss; mean of 3 seeds", "same", "depth, trees and rate by holdout core width"],
    ["arithmetic", "float", "fixed point: 18-bit inputs and weights, 20-bit activations", "18-bit inputs, 20-bit leaf sums"],
    ["FPGA cost", "7,000-8,600 DSPs (57-70% of the chip): does not fit", "DSPs = multiplies per track × 22 tracks / 108 clocks", "LUTs ≈ 15 × (2^depth − 1) + 18 per tree, no DSPs"]],
      size=13.5, col_w=[1.35, 3.5, 3.45, 3.15])

# ---------------------------------------------------------------- 5. inputs, targets, data, score
s = slide("What goes in, what comes out", notes(
    "Not a plot: the inputs, targets, data and score that every plot uses.",
    "Canonical frame: each track's hits are rotated about the beam axis so its innermost hit sits at φ = 0 (FastFit's φ is "
    "measured in that frame; the rotation angle is known exactly from the hit, so this loses nothing). Hit slots: the 6 outer-tracker "
    "layers a track can hit, innermost first; a missing hit has its values zeroed and its present flag 0. The hit offsets are lossless: "
    "with FastFit's 5 numbers and the slot radii every hit can be rebuilt, so they carry exactly the information of the raw hits, on a "
    "µm scale instead of 100 cm. FPGA cost of the extra inputs: offsets ~5 DSP (FastFit's own Kasa residual over 2R, exact to 0.03 µm), "
    "inner-hit fits ~30 multiplies (6-7 DSP) plus 3 square roots and 2 divisions in LUTs. Targets: d0 is predicted directly (FastFit's "
    "d0 is an input); the others are corrections added to FastFit, in µm (z0), µrad (φ), 1e-4 (η) and % of FastFit's curvature (pT, so "
    "pT_new = pT_FastFit / (1 + correction/100)). Displacement: the hits are not shifted rigidly; each is moved along the helix of the new "
    "d0 (barrel hits keep their radius, disk hits their z), keeping its scatter, and all inputs are recomputed (slide 9 shows why). "
    "The z mirror (z → −z, η → −η) is an exact symmetry and doubles the variety; z0 trains on un-mirrored copies only, because the "
    "mirror flips FastFit's constant +196 µm z0 offset. Core width: half the distance between the 15.9% and 84.1% points of the error "
    "distribution, equal to sigma for a Gaussian but blind to the few-% tails that dominate an RMS."))
table(s, X0, 1.6, W0, [
    ["", "#", "what it is"],
    ["FastFit", "5", "its fitted curvature c, η, φ (hits rotated so the innermost hit is at φ = 0), d0 and z0"],
    ["hit offsets", "24", "for each of the 6 hit slots: radius, distance from FastFit's circle (µm), distance from FastFit's z(s) line (µm), present or not"],
    ["inner-hit fits", "4", "d0 of a circle with FastFit's radius through the 2 innermost hits; d0 of the circle through the 3 innermost; z0 of the line "
     "through the 2 innermost; z0 from the innermost hit with FastFit's slope (each minus FastFit's value, µm)"],
    ["raw hits", "30", "x, y, z, r (cm) and present or not, per hit slot (slides 6 and 12 only)"],
    ["targets", "", "d0: the true d0. z0, φ, η: true minus FastFit. pT: the % change of FastFit's curvature that gives the true one"],
    ["training data", "", "43.7k tracks (truth hits), each copied 32 times with its true d0 moved to a random value in ±2 mm and every hit re-propagated "
     "along the new helix; every other copy mirrored in z. 'Prompt-trained' (slides 6-8): the real tracks plus a mirrored copy"],
    ["holdout, test", "", "4,850 holdout tracks pick checkpoints, learning rates, fixed-point bits and BDT settings (net sizes: by hand from the "
     "scans); 12,126 test tracks, scored as the real (prompt) tracks and as one displaced copy each"],
    ["score", "", "core width = half the 16-84% spread of (estimate − truth), the width of the central 68% (slide 3). Barrel: |η| < 0.9"]],
      size=13.5, col_w=[1.75, 0.5, 9.2])

# ---------------------------------------------------------------- 6. what we thought
P = N["prompt_rmse"]
s = slide("We thought FastFit's 5 numbers were enough", notes(
    "Horizontal bars: the d0 RMSE (root-mean-square error) on the 12,126 real prompt test tracks, shorter is better. Top: answering "
    "d0 = 0 for every track. Middle: the 256×128 net of slide 4 with FastFit's 5 numbers as input. Bottom: the same net with the 30 raw "
    "hit numbers added. Both nets were trained on real (prompt) tracks. Real prompt d0 is only about 9 µm wide (the beam spot), so "
    "'always 0' already scores 8.93 µm; FastFit's own d0, off by ~51 µm, would be far off this scale. The nets beat 'always 0' by "
    "only 7% (FastFit's numbers) and 5% (with the hits): adding the hits made it slightly worse. That looked like 'the hits add nothing'; slides 7-8 show why this test "
    "could not see the hits: these nets barely measure d0.",
    f"hits-signal study, prompt regime: 256×128 nets trained on the real (prompt) tracks, 3 seeds × 3 learning rates, best on holdout. "
    f"RMSE on the 12,126 prompt test tracks: guess 0 {P['zero']:.2f}, FastFit only {P['ff'][0]:.2f} ± {P['ff'][1]:.2f}, "
    f"+ raw hits {P['raw'][0]:.2f} ± {P['raw'][1]:.2f} µm. Same picture as the small nets in the earlier decks."))
figure(s, "p01_prompt_bars.png",
       "Trained on real tracks, a net with the hits did slightly worse than one with FastFit's 5 numbers, and both barely beat guessing 0",
       "each bar is the d0 RMSE on the 12,126 real prompt test tracks (shorter = better). Top: answer d0 = 0 for every track. Middle: the "
       "256×128 net (slide 4) on FastFit's 5 numbers. Bottom: the same net with the raw hit coordinates added. Both nets were trained on prompt tracks.",
       w=10.6)

# ---------------------------------------------------------------- 7. not measuring
C_ = N["collapse"]
s = slide("Those nets were not measuring d0", notes(
    "Scatter of predicted vs true d0 (µm) for the prompt-trained 256×128 net on FastFit's 5 numbers, run on displaced test tracks: "
    "every test track re-made with its true d0 moved to a random value in ±2 mm, so x spans the whole range. The dashed diagonal is "
    "what a perfect measurement would give (predicted = true). The orange points are the net's answers; they lie so close together "
    "at 0 that they look like a line (a straight-line fit through them has slope 0.00). For every track the net predicts d0 ≈ 0, because in its training data 0 was always nearly right (true d0 "
    "~9 µm while FastFit is off by ~51 µm). A net in this state ignores its inputs, so it cannot use the hits either: the test on the "
    "previous slide could not have found them.",
    f"Prompt-trained 256×128 on FastFit's 5 numbers, run on the displaced test copies (true d0 flat in ±2 mm): slope "
    f"{C_['slope_disp']:.3f}. On the real prompt tracks its slope is {C_['slope_prompt']:.2f}. True prompt d0 RMS "
    f"{P['zero']:.1f} µm; FastFit's d0 core width {C_['ff_core']:.0f} µm."))
pic(s, "p02_collapse.png", X0, 1.55, 5.2)
callout(s, 6.8, 1.9, 5.6, f"slope {C_['slope_disp']:.2f}", [("prediction ≈ 0 at every true d0, up to ±2 mm", "")], RED)
bullets(s, 6.8, 3.6, 5.6, [
    f"True prompt d0 spread ~{P['zero']:.0f} µm, FastFit d0 resolution ~{C_['ff_core']:.0f} µm: predicting 0 minimises the training loss",
    "A network that does not measure d0 cannot use the hit information"], size=16, h=2.2)
howto(s, "each dot is a displaced test track: x = its true d0, y = the d0 from the prompt-trained net. A net that measures follows the "
         "dashed diagonal (slope 1); this one stays on the flat orange line at 0 (slope 0.00).")

# ---------------------------------------------------------------- 8. flat training
s = slide("Train on a flat ±2 mm d0 and it measures", notes(
    "Two scatters with the same axes as the previous slide (true d0 on x, predicted d0 on y, displaced test tracks). Left: the "
    "prompt-trained net again, flat at 0. Right: the same net and the same 5 inputs, trained instead on tracks whose true d0 was moved "
    "to a random value in ±2 mm (slide 5). Its points follow the diagonal (slope 0.99); their vertical spread around the diagonal is the "
    "d0 resolution. With d0 equally likely anywhere in ±2 mm, answering 0 no longer pays, so the net has to read d0 off its inputs.",
    f"Same net, same 5 FastFit inputs; only the training sample changes: every training track re-made 32 times with true d0 "
    f"shifted by U(±2 mm). Slope on displaced tracks {C_['flat_slope_disp']:.2f}; on the real prompt tracks "
    f"{C_['flat_slope_prompt']:.2f} (it cannot tell a prompt track from a displaced one, so it has to measure). Expect the question: "
    f"on real prompt tracks its RMSE is {HS['disp|ff']['mean']['prompt']['rmse']:.0f} µm against {P['ff'][0]:.1f} µm for the "
    "prompt-trained net; that net scores better only because it predicts ~0, which cannot identify a displaced track (the RMSE is set by tails)."))
figure(s, "p03_measure.png",
       f"Same net, same inputs, only the training d0 changed: slope 0.00 → {C_['flat_slope_disp']:.2f} (and {C_['flat_slope_prompt']:.2f} on real prompt tracks)",
       "both panels: x = true d0, y = predicted d0, displaced test tracks. Left: the net trained on prompt tracks (flat at 0). Right: the "
       "same net and inputs trained on tracks with true d0 spread over ±2 mm: the dots follow the diagonal; their spread around it is the resolution.",
       w=9.7)

# ---------------------------------------------------------------- 9. the leak
L = N["leak"]
s = slide("The first flat-d0 result was inflated by a bug", notes(
    "Bars of the d0 core width (slide 5: the half-width of the central 68% of the error; lower is better) on displaced test tracks, "
    "all η on the left, barrel (|η| < 0.9) on the right. Grey: FastFit. Orange: the earlier study's 32×32 net on FastFit's 5 numbers "
    "(its own recipe: Adam, cosine schedule, batch 256), trained and tested with our old way of displacing tracks. Dark: a 32×32 net "
    "on the same inputs with this talk's recipe (slide 4) and the leak-free displacement. The orange bar looked like a big gain "
    "(31.0 vs 51.1 µm), but it came from a leak: the old shift moved FastFit's d0 but left its φ at the prompt value, and the mismatch "
    "between the two told the net the shift. Leak-free, the same net gets 40.2 µm: a real gain over FastFit, but only outside the barrel.",
    "Old: small-NN/z0d0_64x64/displace.py moved the hits rigidly and added δ to FastFit's d0 input, but kept FastFit's φ input "
    "(canonical frame: innermost hit at φ = 0) at its prompt value. On a real displaced track that φ moves by −δ/r₁ "
    "(r₁ = innermost-hit radius), so φ and d0 together gave δ away. Symptom: those nets had slope 0.6-0.76 on real prompt tracks "
    "(an honest net: ≈1). New: hits-signal/data.py re-propagates every hit along the displaced helix (barrel hits keep their "
    f"radius, disk hits their z, every hit keeps its scatter) and recomputes all inputs. 32×32 on FastFit's 5 numbers, fixed point: "
    f"old {f1(L['old'][0])} / {f1(L['old'][1])} µm, leak-free {f1(L['new'][0])} / {f1(L['new'][1])} µm (all η / barrel)."))
bw = (W0 - 0.5) / 3  # three boxes: how tracks are displaced, then the old and new shift in the colours of their bars
for i, (head, body, fill, color) in enumerate((
        ("How displaced tracks are made",
         "Each prompt track is shifted sideways by a random δ in ±2 mm, so its true d0 becomes d0 + δ.", LIGHT, DARK),
        ("Old shift (orange bars): leaked δ",
         "FastFit's d0 was shifted but its φ was left at the prompt value. On a real track φ also changes, "
         "so the d0–φ mismatch revealed δ.", RED, RGBColor(255, 255, 255)),
        ("Leak-free shift (dark bars)",
         "Every hit is moved along the displaced helix and all FastFit inputs are recomputed from the moved hits.",
         DARK, RGBColor(255, 255, 255)))):
    box(s, X0 + i * (bw + 0.25), 1.5, bw, 1.45, [[(head, "b")], body], fill, 14, color)
pic(s, "p04_leak.png", X0 + (W0 - 10.0) / 2, 3.1, 10.0)
text(s, X0, 6.75, W0, 0.5, [(f"Leak-free: {f1(L['ff'][0])} → {f1(L['new'][0])} µm all η "
                             f"({100 * (1 - L['new'][0] / L['ff'][0]):.0f}% better); barrel {f1(L['ff'][1])} → {f1(L['new'][1])} µm, "
                             "no gain without the hits", "b")], 17, DARK, align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------- 10. fair test
s = slide("A fair test: one net, with and without hits", notes(
    "Not a plot: the design of the test on the next three slides. Left: the two input sets. Middle: the one net, the 256×128 of slide 4, "
    "trained identically for both. Right: each version predicts d0 and its uncertainty σ. Any difference in the results comes from the "
    "hit offsets alone.",
    "hits-signal study. Inputs in the canonical frame (innermost hit at φ = 0). Offsets: per hit slot r, distance to FastFit's "
    "circle [µm], residual to FastFit's z(s) line [µm], mask; with FastFit's 5 numbers every hit can be rebuilt from them, so "
    "nothing is added or lost. Training: Gaussian NLL (mean + σ), 400k AdamW steps of batch 512, lr 3e-3/1e-3/3e-4 × seeds "
    "42/1337/2024, best holdout checkpoint, lr picked on holdout. All 90 nets trained at once on the GPU (74 min)."))
box(s, X0, 2.1, 3.5, 1.0, [[("FastFit: c, η, φ, d0, z0", "b")], "5 numbers"], GREY, 16, RGBColor(0, 0, 0))
box(s, X0, 3.65, 3.5, 1.4, [[("FastFit (5)", "b")], [("+ every hit's offset from", "")], [("the FastFit helix, in µm (24)", "")]], BLUE, 16)
for y in (2.38, 4.13):
    arrow(s, X0 + 3.7, y)
box(s, X0 + 4.5, 2.1, 2.6, 2.95, [[("the same", "")], [("256×128 net", "b")], [("(slide 4)", "")]], DARK, 18)
for y in (2.38, 4.13):
    arrow(s, X0 + 7.3, y)
box(s, X0 + 8.1, 2.1, 3.3, 1.0, [[("d0 and its σ", "b")], "without hits"], GREY, 16, RGBColor(0, 0, 0))
box(s, X0 + 8.1, 3.85, 3.3, 1.0, [[("d0 and its σ", "b")], "with hits"], BLUE, 16)
bullets(s, X0, 5.35, W0, [
    "Same size, same training (leak-free flat ±2 mm d0, 400k steps, 3 learning rates × 3 seeds), same 12,126 test tracks"], size=18)
howto(s, "two input sets (left) go into the same 256×128 net (slide 4), trained the same way; each version outputs d0 and its "
         "uncertainty σ (right). The only difference is whether the hit offsets are in the input.")

# ---------------------------------------------------------------- 11. barrel gain
bd, ba = BOOT["disp|core_barrel|ff_local"], BOOT["disp|core|ff_local"]
s = slide("All of the barrel gain comes from the hits", notes(
    "Bars of the d0 core width on displaced test tracks, all η (left) and barrel (right); lower is better. Grey: FastFit. Dark: the "
    "256×128 net on FastFit's 5 numbers. Blue: the same net with the hit offsets. Error bars: the spread over the 3 training seeds. "
    "Without hits the net beats FastFit overall (51.1 → 40.2 µm) but not in the barrel (16.3 → 16.3): what it learns there is FastFit's "
    "endcap systematics, not new information. With the hits the barrel improves to 13.4 µm (−18%), and the overall width to 36.0 µm.",
    f"Displaced test, 3-seed mean ± sd, float. Paired bootstrap (tracks resampled, 1000×, 3-seed mean predictions), with hits minus "
    f"without: all η {ba[0]:+.1f} µm [{ba[1]:+.1f}, {ba[2]:+.1f}], barrel {bd[0]:+.1f} µm [{bd[1]:+.1f}, {bd[2]:+.1f}]. "
    f"Prompt slopes: without hits {F['prompt_slope']['ff']:.2f}, with {F['prompt_slope']['ff_local']:.2f}."))
figure(s, "p06_barrel_gain.png",
       f"Without hits the 256×128 only matches FastFit in the barrel ({f1(F['ff']['barrel'][0])} µm); with them {f1(F['ff_local']['barrel'][0])} µm "
       f"({100 * (F['ff_local']['barrel'][0] / F['ff']['barrel'][0] - 1):.0f}%, bootstrap 95% range of the gain {abs(bd[2]):.1f}–{abs(bd[1]):.1f} µm)",
       "bars are the d0 core width on displaced test tracks (lower = better), all η (left) and barrel |η| < 0.9 (right). Grey: FastFit. "
       "Dark: the 256×128 net (slide 4) on FastFit's 5 numbers. Blue: the same net with the hit offsets. Error bars: spread over 3 seeds.")

# ---------------------------------------------------------------- 11b. full distributions
DI = N["dist"]
pct = lambda t, k: f"{100 * DI[t][k]['tail']:.1f}%"
NETS = (f"d0: the 256×128 net of slide 11 (FastFit + hit offsets), displaced test. z0: no 256×128 was trained for z0; the largest "
        f"is the {DI['z0']['net']} on FastFit + hit offsets + inner-hit fits, prompt test. Float, 3-seed mean prediction per track.")
R0, Rz = DI["d0"]["real"], DI["z0"]["real"]
s = slide("Real tracks: z0 resolved, d0 below resolution", notes(
    "Predicted against true value for every real (prompt) test track, d0 left and z0 right (2D histogram, log colour scale); the "
    "dashed line is predicted = true. Note the d0 axes: x spans ±40 µm, y ±300 µm. Real d0 is set by the beam spot, about 9 µm wide, "
    "which is smaller than the net's resolution, so the points spread vertically around the diagonal: the net cannot tell where "
    "inside the beam spot a track started, only that it is prompt. z0 spans ±15 cm, far wider than its resolution, so the points lie "
    "on the diagonal. The d0 net is the one trained on flat ±2 mm d0 (slide 9); on the displaced copies its slope is "
    f"{DI['d0']['slope']:.2f}.",
    f"d0: the 256×128 net of slide 11 (FastFit + hit offsets). z0: the {DI['z0']['net']} on FastFit + hit offsets + inner-hit fits "
    "(no 256×128 was trained for z0). Both on the real (prompt) test tracks, float, 3-seed mean prediction per track. True d0 sd {R0['true_sd']:.1f} µm, predicted d0 sd "
    f"{R0['pred_sd']:.0f} µm, core {f1(R0['core'])} µm, slope {R0['slope']:.2f}; z0 slope {Rz['slope']:.2f}, core {f1(Rz['core'])} µm."))
figure_w = 10.5
pic(s, "p11b_corr.png", X0 + (W0 - figure_w) / 2, 1.5, figure_w)
bullets(s, X0, 5.95, W0, [
    f"d0: real tracks are {R0['true_sd']:.0f} µm wide (beam spot), below the {R0['core']:.0f} µm resolution: the points spread "
    f"vertically (slope {R0['slope']:.2f})",
    f"z0: real tracks span ±15 cm, far above the {Rz['core']:.0f} µm resolution: the points lie on the diagonal"], size=16, h=1.0)

# ---------------------------------------------------------------- 11c. error distributions
s = slide("Error distributions: narrower core, fewer tails", notes(
    "The error (predicted − true) of every test track, d0 left and z0 right, log scale so the tails show. Grey: FastFit. Blue: the "
    "net. Dotted lines: ±3 FastFit core widths; 'tails' in the legend is the fraction of tracks outside them. The net is narrower in "
    "the core and has fewer tracks in the tails. FastFit's z0 is offset by about +200 µm; the net removes the offset.",
    f"{NETS} The d0 core here is {f1(DI['d0']['nn']['core'])} µm, against {f1(F['ff_local']['all'][0])} µm on slide 11 (the "
    f"3-seed mean of per-seed widths). Tails cut: d0 ±{DI['d0']['cut']:.0f} µm, z0 ±{DI['z0']['cut']:.0f} µm. Median error: z0 "
    f"FastFit {DI['z0']['ff']['median']:+.0f} µm, net {DI['z0']['nn']['median']:+.1f} µm; d0 both within 0.3 µm of 0."))
pic(s, "p11c_err.png", X0 + (W0 - figure_w) / 2, 1.5, figure_w)
bullets(s, X0, 5.95, W0, [
    f"Tracks beyond ±3 FastFit core widths (dotted lines): d0 {pct('d0', 'ff')} → {pct('d0', 'nn')}, "
    f"z0 {pct('z0', 'ff')} → {pct('z0', 'nn')}",
    f"FastFit's z0 is offset by {DI['z0']['ff']['median']:+.0f} µm; the net removes the offset "
    f"(median {DI['z0']['nn']['median']:+.1f} µm)"], size=16, h=1.0)

# ---------------------------------------------------------------- 12. offsets, not raw coordinates
T = N["track"]
s = slide("The hits must go in as µm offsets, not x, y, z", notes(
    "Three panels. Left: one barrel test track's hits in the transverse plane, in cm, with FastFit's fitted circle: at this scale "
    "every hit sits on the circle, which is how the raw coordinates look to the net. Middle: the same hits as their distance from "
    "FastFit's circle, in µm, against the hit radius: a pattern of a few µm that carries the d0 information. Right: barrel d0 core "
    "width of the 256×128 net with no hits, with the raw x, y, z, and with the offsets. Raw coordinates are ~100 cm numbers whose "
    "useful part is about a millionth of their size; the net would have to subtract FastFit's circle itself to see it, and it does "
    "that poorly. The offsets hand it the same numbers directly.",
    f"Example: barrel test track, pT {T['pt']:.0f} GeV, FastFit d0 off by {T['ff_err']:.0f} µm; its hits sit "
    f"{min(abs(v) for v in T['dxy']):.1f}-{max(abs(v) for v in T['dxy']):.1f} µm from FastFit's circle. Raw x, y, z in the canonical "
    f"frame are the small-NN hits block. Barrel core, 256×128: no hits {f1(F['ff']['barrel'][0])}, + raw {f1(F['ff_raw']['barrel'][0])}, "
    f"+ offsets {f1(F['ff_local']['barrel'][0])} µm. On prompt training raw hits even hurt: RMSE {BOOT['prompt|rmse|ff_raw'][0]:+.2f} µm, offsets "
    f"{BOOT['prompt|rmse|ff_local'][0]:+.2f} µm (paired bootstrap of the 3-seed mean predictions; slide 6's +{P['raw'][0] - P['ff'][0]:.2f} is the "
    f"difference of per-seed means). Side remark, not tested: in 18-bit fixed point a ±110 cm coordinate steps by {2 * 110e4 / 2 ** 18:.1f} µm, "
    "coarser than the offsets themselves."))
figure(s, "p07_offsets.png",
       f"Same hits, same information: as raw x, y, z they gain {f1(F['ff']['barrel'][0] - F['ff_raw']['barrel'][0])} µm in the barrel, as µm offsets "
       f"from FastFit's helix {f1(F['ff']['barrel'][0] - F['ff_local']['barrel'][0])} µm",
       "left: one barrel track's hits in x-y (cm) with FastFit's circle; at this scale every hit is on the circle. Middle: the same hits "
       "as their distance from the circle (µm) vs hit radius. Right: barrel d0 core width of the 256×128 net with no hits, raw hits, or offsets.")

# ---------------------------------------------------------------- 13. every pT
BP = N["by_pt"]
gains = [100 * (1 - r["ff_local"] / r["ff"]) for r in BP]
s = slide("The gain holds at every pT", notes(
    "Barrel d0 core width (log scale) in 5 bins of true pT, displaced test tracks. Grey open circles: FastFit. Dark grey squares: the "
    "256×128 net without hits. Blue diamonds: the same net with the hit offsets; each percentage is the change from adding the hits "
    "in that bin. All lines fall with pT because high-pT tracks undergo less multiple scattering. The net without hits sits on "
    "FastFit in every bin (no new information in the barrel); with the hits it is better in every bin, so the gain is not from one region of pT.",
    "Barrel, displaced test, 3-seed mean predictions, 256×128 float. Percentages: net with hits vs the same net without. Tracks per bin: "
    + ", ".join(f"{r['lo']}+: {r['n']}" for r in BP) + "."))
figure(s, "p08_by_pt.png",
       f"Without hits the net follows FastFit in every bin; adding the hits makes it {min(gains):.0f}–{max(gains):.0f}% better in each",
       "barrel d0 core width (log scale) in 5 bins of true pT. Grey open: FastFit. Dark grey: the 256×128 net without hits. Blue: with the hit "
       "offsets; % = change from adding the hits. Lines fall with pT because fast tracks scatter less.")

# ---------------------------------------------------------------- 14. a better fit does not help
FT = N["fit"]
s = slide("Changing the fit method does not help", notes(
    "Bars of the d0 core width of three classical fits (no nets) on the prompt test tracks, all η (left) and barrel (right): FastFit "
    "(an algebraic circle fit, then a straight line in z against arc length), the same split fit with a geometric circle, and a joint "
    "least-squares 3D helix fit. All three weight every hit equally, and they agree to 0.1 µm: the way the circle is fitted is not "
    "what limits d0.",
    f"split-vs-3d study, prompt test tracks: FastFit (Kasa circle, then a line in z(s)), the same split fit with a geometric circle, "
    f"and a joint least-squares 3D helix fit. d0 core {', '.join(f1(v) for v in FT['core'])} µm (barrel "
    f"{', '.join(f1(v) for v in FT['core_barrel'])}); per track the joint and split d0 differ by 0.02 µm (median). The truth hits sit "
    f"{FT['hit_rms_median']:.1f} µm (median per-track RMS) from FastFit's circle in x-y (the split-vs-3d summary's 2.5 µm is the joint "
    "fit's 3D residual): the fit is not the limit; multiple scattering deflects the track before and between the layers. All three "
    "fits weight the hits equally; weighting them differently is what helps (next slide)."))
figure(s, "p08b_fit.png",
       f"All equal-weight fits agree: hit residuals of {FT['hit_rms_median']:.1f} µm, d0 core width of {FT['core'][0]:.0f} µm. The limit is "
       "multiple scattering, not the fit method",
       "bars are the d0 core width of three classical fits (no nets) on the prompt test tracks, all η (left) and barrel (right): FastFit's "
       "algebraic circle, a geometric circle, and a joint 3D helix fit. All weight the hits equally.")

# ---------------------------------------------------------------- 15. why: inner hits
s = slide("Why: inner hits constrain d0 and z0 best", notes(
    "Bars of the core width, lower is better. Grey: FastFit, which fits all hits with equal weight. Pink: a simple fit that uses only "
    "the 2 innermost hits. Left pair: d0 (all η, barrel), from a circle with FastFit's radius through those 2 hits. Right pair: z0, from "
    "a straight line z(s) through them. The 2-hit fits are better everywhere. Multiple scattering deflects the track at every layer, so "
    "the outer hits extrapolate to the beamline less precisely than the inner ones; an equal-weight fit over-weights them.",
    "fpga-config/classic.py. d0: circle with FastFit's radius through the 2 innermost hits (centre nearest FastFit's). z0: straight "
    "line z(s) through the 2 innermost hits, s = FastFit's arc length, minus its constant offset measured on the holdout. "
    "Truth hits have no measurement error: with real stubs (PS z ~0.4 mm) a 2-hit line would be much worse, so the nets "
    "below learn the weighting instead of hard-coding it. Cost: ~30 multiplies (6-7 DSP), 3 square roots and 2 divisions per track."))
figure(s, "p09_inner.png",
       "Multiple scattering degrades the outer hits, but FastFit weights all hits equally; a fit to the 2 innermost hits alone improves on it (~6 DSP)",
       "bars are core widths (lower = better). Grey: FastFit (all hits, equal weight). Pink: a fit that uses only the 2 innermost hits. "
       "Left: d0 (circle with FastFit's radius through them), all η and barrel. Right: z0 (straight line through them).")

# ---------------------------------------------------------------- 16. 16x16 is enough
B32 = FC["chosen"]["32x32|d0|ff_xy_cl"]
s = slide("A 16×16 net on top is enough for d0", notes(
    "d0 core width (y) against the DSPs one net costs (x, log scale), all η (left) and barrel (right); each point is one net size "
    "from 4×4 to 64×64, each line one input set: FastFit only (black), FastFit + inner-hit fits (pink), FastFit + inner-hit fits + all hit "
    "offsets (blue). Dashed lines: FastFit, and the inner-hit circle used alone with no net. The circle marks the chosen 16×16 (88 DSP). "
    "A line going flat means a bigger net buys nothing. Error bars: spread over 3 seeds. All nets fixed point (slide 4).",
    f"Fixed point, 3-seed mean ± sd, displaced test. 16×16 on FastFit + 4 inner-hit fits: {f1(D0['disp_fixq']['core'])} / "
    f"{f1(D0['disp_fixq']['core_barrel'])} µm, {D0['dsp']} DSP. Largest useful (32×32 + xy offsets + fits): "
    f"{f1(B32['disp_fixq']['core'])} / {f1(B32['disp_fixq']['core_barrel'])} µm, {B32['dsp']} DSP. Inner-hit fits as inputs let small "
    "nets skip learning the fit; hit offsets on top add little once the fits are there. Slide 21 repeats this for all five parameters."))
figure(s, "p10_pareto.png",
       f"16×16 on FastFit + the inner-hit fits: {f1(D0['disp_fixq']['core'])} µm for {D0['dsp']} DSP; four times the DSPs buys only about 1 µm more",
       "x: DSPs per net (log), one point per net size (4×4 to 64×64); y: d0 core width, all η (left) and barrel (right). Each line is an "
       "input set; dashed: FastFit and the inner-hit circle alone. Circle: the chosen 16×16 (88 DSP).")

# ---------------------------------------------------------------- 17. d0 every bin
cov = FC["coverage"]["d0|disp"]
BN = N["bins"]["d0"]
s = slide(f"d0: better than FastFit in {BN['better']} of {BN['total']} bins", notes(
    "The same plots as the last deck. Each coloured line is one bin of true pT; each point is the spread (SD) of the d0 error for "
    "tracks in a 0.2-wide bin of true |η|, on a log scale, with 16-84% bootstrap error bars. Left: FastFit; right: the chosen 16×16 net "
    "on FastFit + inner-hit fits; same axes, so every point that is lower on the right is a gain. Displaced test tracks; bins with "
    "fewer than 20 tracks are not drawn; the shaded band at high |η| is outside the tracker acceptance. The net's curves use the mean "
    "prediction of its 3 seeds.",
    f"Core width {f1(FFd['core'])} → {f1(D0['disp_fixq']['core'])} µm, barrel {f1(FFd['core_barrel'])} → {f1(D0['disp_fixq']['core_barrel'])}. "
    f"Slope on real prompt tracks {D0['prompt_fixq']['slope']:.2f} (FastFit 1.25). Predicted σ: {100 * cov[0]:.0f}% of tracks inside "
    f"±1σ, {100 * cov[1]:.0f}% inside ±2σ. Fixed point vs float: {abs(D0['disp_fixq']['core'] - D0['disp_float']['core']):.2f} µm. "
    + "".join(f"Worse bin: pT {w['pt']:g}+ GeV, |η| {w['eta'] - 0.1:.1f}-{w['eta'] + 0.1:.1f} ({w['n']} tracks): SD {w['ff']:.0f} → {w['net']:.0f} µm. "
              for w in BN["worse"])
    + f"Expect the question: RMSE on real prompt tracks is {D0['prompt_fixq']['rmse']:.0f} µm (FastFit tails), against ~8 µm for a net "
    "that predicts ~0; only a net that measures d0 can identify a displaced track."))
pic(s, "p11_d0_ff.png", X0, 1.55, 5.5)
pic(s, "p11_d0_net.png", X0 + 5.95, 1.55, 5.5)
bullets(s, X0, 5.47, W0, [
    f"16×16 net: core {f1(FFd['core'])} → {f1(D0['disp_fixq']['core'])} µm, barrel {f1(FFd['core_barrel'])} → "
    f"{f1(D0['disp_fixq']['core_barrel'])} µm; worse only in one low-pT bin"], size=18, h=0.7)
howto(s, "as in the last deck: each line is a true-pT bin, each point the spread of the d0 error in a 0.2-wide |η| bin (log scale), "
         "with bootstrap error bars. Left: FastFit. Right: the 16×16 net. Same axes: lower on the right = better.")

# ---------------------------------------------------------------- 18. z0
covz = FC["coverage"]["z0|prompt"]
s = slide("z0: the first net that beats FastFit", notes(
    "As on the previous slide, for z0 on the prompt test tracks: each coloured line is a bin of true pT, each point the spread (SD) of "
    "the z0 error in a 0.2-wide |η| bin, log scale, bootstrap error bars. Left: FastFit; right: the 8×8 net on FastFit + inner-hit fits. "
    "Lower on the right = better; every line drops. The net's curves use the mean prediction of its 3 seeds. On truth hits the "
    "2-innermost-hit line alone (slide 15) does as well as this net (74.5 / 13.6 µm all η / barrel): the net is there for real stubs, "
    "where z is measured to ~0.4 mm and a 2-hit line will not hold up.",
    f"Last deck: 'z0 resolution: NN = FastFit, every bin', the gain was only the constant +196 µm offset. The hits change that. "
    f"8×8 on FastFit + 4 inner-hit fits, {Z0['dsp']} DSP, fixed point: core {f1(FFz['core'])} → {f1(Z0['prompt_fixq']['core'])} µm, "
    f"barrel {f1(FFz['core_barrel'])} → {f1(Z0['prompt_fixq']['core_barrel'])}; the 2-innermost-hit line alone gives "
    f"{f1(CLz['core'])} / {f1(CLz['core_barrel'])}. σ coverage {100 * covz[0]:.0f}% / {100 * covz[1]:.0f}% at 1 / 2σ. z0 trains on "
    "the un-mirrored copies only (the z-mirror flips FastFit's +196 µm offset)."))
pic(s, "p12_z0_ff.png", X0, 1.55, 5.5)
pic(s, "p12_z0_net.png", X0 + 5.95, 1.55, 5.5)
bullets(s, X0, 5.47, W0, [
    f"Last deck: “z0 NN = FastFit, every bin”. With the inner hits an 8×8 net ({Z0['dsp']} DSP) is better in all {N['bins']['z0']['total']} bins "
    f"({f1(FFz['core'])} → {f1(Z0['prompt_fixq']['core'])} µm); on truth hits the 2-hit line alone does as well, the net is for real stubs"],
        size=16, h=0.7)
howto(s, "as on the previous slide, for z0 on prompt test tracks: each line a true-pT bin, each point the spread of the z0 error in a "
         "0.2-wide |η| bin (log scale). Left: FastFit. Right: the 8×8 net on FastFit + inner-hit fits.")

# ---------------------------------------------------------------- 19. phi and eta
chg = lambda t, k, q: 100 * (O[t][k]["disp"][q][0] / O[t]["fastfit"]["disp"][q] - 1)
s = slide("φ and η: the barrel gain needs the hits", notes(
    "Bars of the change in core width relative to FastFit (below 0 = better), for φ (left) and η (right), all η and barrel, displaced "
    "test tracks. Dark: an 8×8 net without hits. Blue: an 8×8 net with the inner-hit fits. For φ the net without hits already gains 19% "
    "overall, but all of it in the endcap, and a 0-DSP lookup table (the median correction per charge, η and curvature bin) gets almost "
    "the same: it is a FastFit systematic, not new information. In the barrel only the hits help. Checks: these nets give the same "
    "widths on untouched prompt tracks, their corrections have the right size, and they beat FastFit in every |η| and pT bin.",
    "fpga-config, same leak-free data and recipe as d0 (slide 4; flat ±2 mm training, 300k steps, 3 lr × 3 seeds, holdout-calibrated "
    "fixed point); targets are corrections to FastFit (slide 5). Core widths, displaced test (prompt test the same to 1%): φ FastFit "
    + "{:.3f} / {:.4f} mrad, without hits {:.3f} / {:.4f}, with {:.3f} / {:.4f}; η FastFit {:.2f} / {:.3f} ×10⁻⁴, without {:.2f} / {:.3f}, "
      "with {:.2f} / {:.3f} (all η / barrel). The 0-DSP table gives φ 0.246 / 0.0889. A 16×16 or the per-hit offsets add about 1% more. "
      "Calibration slope (median true vs median predicted correction, central 80%): φ 0.92, η 0.90, so they over-correct by ~10% there "
      "and under-correct in the tails.".format(
        O["phi"]["fastfit"]["disp"]["core"], O["phi"]["fastfit"]["disp"]["core_barrel"], O["phi"]["8x8|ff"]["disp"]["core"][0],
        O["phi"]["8x8|ff"]["disp"]["core_barrel"][0], O["phi"][CH["phi"]]["disp"]["core"][0], O["phi"][CH["phi"]]["disp"]["core_barrel"][0],
        O["eta"]["fastfit"]["disp"]["core"], O["eta"]["fastfit"]["disp"]["core_barrel"], O["eta"]["8x8|ff"]["disp"]["core"][0],
        O["eta"]["8x8|ff"]["disp"]["core_barrel"][0], O["eta"][CH["eta"]]["disp"]["core"][0], O["eta"][CH["eta"]]["disp"]["core_barrel"][0])))
figure(s, "p13_phi_eta.png",
       f"Without hits a net gains at most 1% in the barrel (φ's {chg('phi', '8x8|ff', 'core'):.0f}% is all endcap); with the inner-hit fits an "
       f"8×8 ({O['phi'][CH['phi']]['dsp']} DSP each) gets φ {chg('phi', CH['phi'], 'core_barrel'):.0f}% and η {chg('eta', CH['eta'], 'core_barrel'):.0f}% there",
       "bars are the change of the core width relative to FastFit (below 0 = better) for φ (left) and η (right), all η and barrel. "
       "Dark: an 8×8 net without hits. Blue: an 8×8 net with the inner-hit fits.", size=17)

# ---------------------------------------------------------------- 20. pT
PT, BE = O["pt"], N["pt_bias_by_eta"]
s = slide("pT: fix FastFit's bias, then add the hits", notes(
    "Bars of the pT core width in % (error = pT / true pT − 1; lower is better), all η (left) and barrel (right), displaced test. Grey: "
    "FastFit. Green: a lookup table that removes FastFit's average bias in each |η| bin, no net. Dark: an 8×8 net without hits. Blue: an "
    "8×8 net with the hit offsets. FastFit's bias grows with |η|, so pooling all η smears the error distribution: the table re-centres "
    "each |η| bin and nearly halves the all-η width. Inside one bin a table changes nothing (barrel 0.72 → 0.70%); only the hits narrow it.",
    f"pT error = pT/true pT - 1. FastFit's pT is {PT['fastfit']['disp']['bias']:+.2f}% high on average, by an amount that grows with "
    f"|η|; a median correction per FastFit |η| bin (0.2 wide, measured on the holdout) takes the core from "
    f"{PT['fastfit']['disp']['core']:.2f}% to {PT['lut']['disp']['core']:.2f}% at no DSP cost. The 8×8 on FastFit + the per-hit "
    f"offsets ({PT[CH['pt']]['dsp']} DSP) gets {PT[CH['pt']]['disp']['core'][0]:.2f}% (barrel {PT['fastfit']['disp']['core_barrel']:.2f} → "
    f"{PT[CH['pt']]['disp']['core_barrel'][0]:.2f}%); the inner-hit fits alone help less here ({PT['8x8|ff_cl']['disp']['core'][0]:.2f}%), "
    "curvature uses the whole lever arm. The |η| table gives 92% of the all-η gain but only 22% of the barrel gain (a finer table by "
    "charge, η and curvature: 36%)."))
figure(s, "p14_pt.png",
       f"FastFit's pT reads high by an amount that grows with |η| ({BE[0][1]:+.1f}% central, up to {BE[-1][1]:+.1f}% above "
       f"|η| {BE[-1][0]:.1f}): a lookup table fixes that for free, the hit offsets add another "
       f"{100 * (1 - PT[CH['pt']]['disp']['core'][0] / PT['lut']['disp']['core']):.0f}%",
       "bars are the pT core width in % (lower = better), all η (left) and barrel (right). Grey: FastFit. Green: a lookup table that "
       "removes FastFit's average bias per |η| bin (no net, 0 DSP). Dark: 8×8 net without hits. Blue: 8×8 net with the hit offsets.", size=17)

# ---------------------------------------------------------------- 21. bigger nets
SC, SV = N["scaling"], N["size_curves"]
best = lambda q: min((y, t) for t in ("d0", "z0", "phi", "pt", "eta") for _, y, _ in SV[f"{t}|{q}"])
b_all = best("core")
s = slide("Bigger nets do not help", notes(
    "Each line is one parameter's chosen net (the star at 0%) and the same inputs at every bigger size up to 128×128; x: the DSPs one net "
    "costs (log scale), y: its core width relative to the chosen net (below 0 = better), all η (left) and barrel (right). Dotted: the "
    "~2k-DSP budget. All lines stay within a few % of 0, except z0 in the barrel: 4 to 100 times the DSPs buys at most 3% (all η) and "
    "4% (barrel, pT). In the barrel z0 even gets worse "
    "with size (bigger nets overfit it), and d0 does not improve at all.",
    f"Fixed point, 3-seed means; the 128×128 nets drawn cost 3,625 DSP, 30% of the chip. Best change: {b_all[0]:.1f}% all η, "
    f"{best('core_barrel')[0]:.1f}% barrel (both {b_all[1]}). "
    "Picking the best size and inputs on the holdout tracks instead of by hand: d0 keeps the 16×16; z0 32×32 (−0.8% all η, but barrel "
    "+12%); φ 16×16 with offsets (−0.6%); pT 32×32 with offsets (−2.9%, 6.4× the DSPs); η 64×64 with offsets and fits (−0.7%). Big nets "
    "reach their best holdout loss at a median 13-36% of training: they overfit. The nets added for this scan (φ, pT, η from 32×32 up, the "
    "64×64 d0 and z0 nets with inner-hit fits, all 128×128) ran 200k instead of 300k steps; that does not limit them for the same reason."))
figure(s, "p15_size.png",
       f"Nets up to 128×128 (30% of the chip) beat the chosen ones by at most {abs(b_all[0]):.0f}% overall and {abs(best('core_barrel')[0]):.0f}% in the "
       "barrel (pT); z0's barrel even gets worse",
       "each line is one parameter's chosen net (star) and the same inputs at every bigger size; x: DSPs per net (log), y: core width "
       "relative to the chosen net (below 0 = better), all η (left) and barrel (right). Dotted: the ~2k-DSP budget.")

# ---------------------------------------------------------------- 22. more data
LC = N["learning"]
lc_max = lambda z: max((LC[f"{t}|{z}"][0], t) for t in ("d0", "z0", "phi", "pt", "eta"))
s = slide("More training data barely helps", notes(
    "The chosen inputs of each parameter at 16×16 (left) and 64×64 (right), trained on a random 25%, 50% or 100% of the 43.7k training "
    "tracks (each with all 32 displaced copies). y: the core width relative to the full-data net (above 0 = worse), all η. If the nets "
    "were starved of data, a quarter of it would hurt a lot; it costs at most a few %, mostly for pT. Nets and BDTs (next slide) also "
    "stop at the same widths on the same inputs: within a few %, the limit is what these inputs carry, not the model.",
    f"Largest loss at 25%: 16×16 {lc_max('16x16')[0]:.1f}% ({lc_max('16x16')[1]}), 64×64 {lc_max('64x64')[0]:.1f}% ({lc_max('64x64')[1]}). "
    "The 64×64 gains per doubling (0.5-2.2% from 50% to 100%) have not flattened yet, so more simulation could give bigger nets a few % "
    "more. The 16×16 points at 25/50% ran 200k steps against 300k at 100%, which if anything overstates their data effect. Not tried: "
    "deeper nets, other inputs, a scattering-aware fit."))
figure(s, "p16_data.png",
       f"A quarter of the training tracks costs at most {lc_max('16x16')[0]:.0f}% (16×16) or {lc_max('64x64')[0]:.1f}% (64×64): more data would buy a few % at most",
       "the chosen inputs at 16×16 (left) and 64×64 (right), trained on 25%, 50% or 100% of the 43.7k training tracks; y: core width "
       "relative to the full-data net (above 0 = worse), all η.")

# ---------------------------------------------------------------- 23. BDTs
cheap = lambda t: SC[t]["bdt_cheap"]
s = slide("BDTs match the nets, in LUTs instead of DSPs", notes(
    "Bars of the change in core width relative to FastFit (below 0 = better) for each parameter, all η (left) and barrel (right). Blue: "
    "the chosen net, which costs DSPs. Dark pink: an XGBoost BDT (slide 4) using at most the same share of the chip, counted in LUTs "
    "instead of DSPs. Light pink: the best BDT of the whole sweep, whatever its size. The three bars match within about 2% everywhere: "
    "a BDT is about as good as a net here, so the choice between them is about which FPGA resource is free, DSPs or LUTs.",
    "Same chip share: the BDT's estimated LUTs / 1,728,000 ≤ the net's DSPs / 12,288; picked on the holdout. Costs: "
    + ", ".join(f"{t} {cheap(t)['key'][1]} trees × depth {cheap(t)['key'][0]} ({cheap(t)['luts'] / 1e3:.1f}k LUTs)" for t in ("d0", "z0", "phi", "pt", "eta"))
    + f"; all five {N['scaling_total_bdt_luts'] / 1e3:.0f}k LUTs = {100 * N['scaling_total_bdt_luts'] / 1.728e6:.1f}% of the VU13P, no DSPs (the "
    "inputs still need their 11 DSP). LUT counts are our estimate; conifer's published synthesis (Summers et al., JINST 15 P05026) is 1.2-1.4× "
    "lower at 18 bits. Fixed point costs the BDTs ≤0.1% (leaf rounding); a refit on uncast inputs differs by −0.3 to +1.0%. BDTs give no "
    "per-track σ, and they need the hits as much as the nets (without them, z0 and η do not improve at all)."))
figure(s, "p17_bdt.png",
       f"All five as BDTs: about {N['scaling_total_bdt_luts'] / 1e3:.0f}k LUTs ({100 * N['scaling_total_bdt_luts'] / 1.728e6:.1f}% of the chip) "
       f"and only the inputs' {CL_DSP + OFF_DSP} DSP, within ~2% of the nets ({TOTAL_DSP} DSP, {100 * TOTAL_DSP / 12288:.1f}%)",
       "bars are the change of the core width relative to FastFit (below 0 = better), all η (left) and barrel (right). Blue: the chosen "
       "net. Dark pink: an XGBoost BDT using at most the same share of the chip (in LUTs). Light pink: the best BDT of the sweep.")

# ---------------------------------------------------------------- 24. what to build
ff_ = lambda t, q: O[t]["fastfit"]["disp"][q]
nn_ = lambda t, q: O[t][CH[t]]["disp"][q][0]
row = lambda name, what, dsp, a, b, c, d, u: [name, what, str(dsp), f"{a} → {b} {u}", f"{c} → {d} {u}"]
s = slide(f"What to build: {TOTAL_DSP} DSP for all five", notes(
    "Not a plot: the recommended configuration, one row per parameter: the net, its DSP cost, and the core width of FastFit and of the "
    "net, all η and barrel. The two last rows add the inputs' cost and the total.",
    "All fixed point (18-bit inputs and weights, 20-bit activations, round-to-nearest, integer bits calibrated on the holdout), "
    "3-seed means, truth hits. d0, φ, η, pT on the displaced test, z0 on the prompt test; each net gives the same widths on both. "
    "DSP = multiplies per track × 22 / 108 (240 MHz, TMUX 18); FastFit itself not counted; no synthesis yet. "
    "Inner-hit fits: about 30 multiplies (6-7 DSP, 6 counted) plus 3 square roots and 2 divisions per track (LUTs). The ~2k DSP NN budget "
    "is our working assumption (track finding + NN in about half of one VU13P). FastFit-only nets (no hits) already give d0 "
    f"{f1(FC['chosen']['16x16|d0|ff']['disp_fixq']['core'])} µm, so of d0's gain the hits give the barrel part and "
    f"{f1(FC['chosen']['16x16|d0|ff']['disp_fixq']['core'] - D0['disp_fixq']['core'])} µm all-η; z0 and η gain only with hits. "
    "Stub resolution (r-phi ~25-30 µm, PS z ~0.4 mm) is far above the 1.5 µm truth-hit residuals. Zero-DSP fallbacks: inner-hit circle for d0 "
    f"({f1(CLd['core'])} µm), 2-hit line for z0 ({f1(CLz['core'])} µm; these two need the inner-hit fits, 6-7 DSP), bias table for pT "
    f"({PT['lut']['disp']['core']:.2f}%, 0 DSP), or all five as BDTs (slide 23). On truth hits the z0 net only matches the 2-hit line; "
    "it is kept for real stubs. The sizes were set by hand from the scans as the smallest net on the plateau; slide 21 shows bigger ones."))
table(s, X0, 1.75, W0, [
    ["Parameter", "What to build", "DSP", "FastFit → new, all η", "barrel"],
    row("d0", "16×16 NN on FastFit + inner-hit fits", D0["dsp"], f1(FFd["core"]), f1(D0["disp_fixq"]["core"]), f1(FFd["core_barrel"]),
        f1(D0["disp_fixq"]["core_barrel"]), "µm"),
    row("z0", "8×8 NN on FastFit + inner-hit fits", Z0["dsp"], f1(FFz["core"]), f1(Z0["prompt_fixq"]["core"]), f1(FFz["core_barrel"]),
        f1(Z0["prompt_fixq"]["core_barrel"]), "µm"),
    row("φ", "8×8 NN on FastFit + inner-hit fits", O["phi"][CH["phi"]]["dsp"], f"{ff_('phi', 'core'):.3g}", f"{nn_('phi', 'core'):.3g}",
        f"{ff_('phi', 'core_barrel'):.3g}", f"{nn_('phi', 'core_barrel'):.3g}", "mrad"),
    row("η", "8×8 NN on FastFit + inner-hit fits", O["eta"][CH["eta"]]["dsp"], f"{ff_('eta', 'core'):.2f}", f"{nn_('eta', 'core'):.2f}",
        f"{ff_('eta', 'core_barrel'):.2f}", f"{nn_('eta', 'core_barrel'):.2f}", "×10⁻⁴"),
    row("pT", "8×8 NN on FastFit + per-hit offsets", O["pt"][CH["pt"]]["dsp"], f"{ff_('pt', 'core'):.2f}", f"{nn_('pt', 'core'):.2f}",
        f"{ff_('pt', 'core_barrel'):.2f}", f"{nn_('pt', 'core_barrel'):.2f}", "%"),
    ["Inputs", "4 inner-hit fits + per-hit offsets", str(CL_DSP + OFF_DSP), "", ""],
    ["Total", f"five nets + inputs = {100 * TOTAL_DSP / 12288:.1f}% of one VU13P", str(TOTAL_DSP), "", ""]],
      size=15, col_w=[1.3, 4.25, 0.75, 2.7, 2.45])
bullets(s, X0, 4.65, W0, [
    f"Alternative: the same five corrections as BDTs, about {N['scaling_total_bdt_luts'] / 1e3:.0f}k LUTs and {CL_DSP + OFF_DSP} DSP for the inputs (slide 23); "
    "bigger nets buy ≤4%, more data a few % (slides 21-22)",
    "Caveat: truth hits (no measurement error) and no synthesis yet: the inner-hit gains need retraining on stubs before we trust them"],
        size=16, h=1.3)
howto(s, "core width = half the 16-84% spread of (estimate − truth), all η and barrel |η| < 0.9, fixed point; d0, φ, η, pT on displaced "
         "test tracks, z0 on prompt ones. DSPs per net from the multiply count (slide 4).")

prs.save(OUT)
print(OUT, len(prs.slides), "slides")
