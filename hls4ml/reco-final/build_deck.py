"""Build 'reco final - fall26.pptx': the sim-hit recipe on reco hits, from the start. The 1 sigma resolution, then step 1: FastFit and
the sim-trained nets on reco hits, and step 2: the same nets retrained on reco hits, each with the 1 sigma resolution vs |eta| and vs pT
for all five track parameters (methods overlaid, as in the RecoHits video).
Same template, layouts and helpers as reco-deck/build_deck.py ('d0 vs η - fall26.pptx' is the template: theme, fonts, slide size; its
slides are dropped). One point per slide: the title says it, the figure shows it, a takeaway line backs it up; speaker
notes say what the slide shows, then the numbers. Every number comes from
make_plots.py (plots/numbers.json).

Needs python-pptx (not in the project venvs):
  python3 -m venv /tmp/pptxenv && /tmp/pptxenv/bin/pip install python-pptx pymupdf matplotlib
  /tmp/pptxenv/bin/python hls4ml/reco-final/make_plots.py && /tmp/pptxenv/bin/python hls4ml/reco-final/build_deck.py   # from outerML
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
OUT = HERE / "reco final - fall26.pptx"
N = json.loads((PLOTS / "numbers.json").read_text())
SIMDECK = json.loads((HERE.parent / "hits-deck" / "plots" / "numbers.json").read_text())  # sim nets, predicted vs true per pT group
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


def notes(plot, numbers):
    """speaker notes: what the plot (or slide) shows, then the numbers and details behind it"""
    return f"WHAT THE SLIDE SHOWS. {plot}\n\nNUMBERS AND DETAILS. {numbers}"


def figure(s, name, takeaway, w=10.0, y=1.55, size=18):
    """the standard plot slide: plot centred in the content column, the takeaway right under it"""
    with Image.open(PLOTS / name) as im:
        h = w * im.height / im.width
    pic(s, name, X0 + (W0 - w) / 2, y, w)
    bullets(s, X0, y + h + 0.06, W0, [takeaway], size=size, h=0.7)




import math

T5 = ("d0", "z0", "phi", "pt", "eta")
T = N["table"]                                        # method -> param -> group (d0 um, z0 um, phi mrad, pT %, eta 1e-4)
SC = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)         # z0 shown in mm
U = dict(d0=" µm", z0=" mm", phi=" mrad", pt="%", eta="×10⁻⁴")
UNIT = dict(d0="µm", z0="mm", phi="mrad", pt="% of true pT", eta="10⁻⁴")
PN = dict(d0="d0", z0="z0", phi="φ", pt="pT", eta="η")
OV = N["overlay"]
PTB = ("0-30", "30-65", "65-100", "100-135", "≥135")
NTR = N["n_tracks"]


def f3(x):
    """3 significant digits, no exponent"""
    return f"{x:.{max(0, 2 - math.floor(math.log10(abs(x))))}f}"


v = lambda m, t, g="all": SC[t] * T[m][t][g]
fv = lambda m, t, g="all": f3(v(m, t, g)) + U[t]
rat = lambda a, b, t, g="all": T[a][t][g] / T[b][t][g]
NAMES = dict(ff_sim="FastFit, sim hits", sim_sim="NN trained on sim, sim hits", ff_reco="FastFit, reco hits",
             sim_reco="NN trained on sim, reco hits", reco_reco="NN trained on reco, reco hits")


def tag(s, label):
    """which part of the story the slide belongs to, top right"""
    text(s, X0, 0.22, W0, 0.4, [(label, "")], 12, GREY, align=PP_ALIGN.RIGHT)


def ov_notes(t, keys):
    """the numbers behind one overlay figure: per method, all / barrel / endcap, then per true-pT group"""
    return " ".join(f"{NAMES[m]}: {fv(m, t)} / {fv(m, t, 'barrel')} / {fv(m, t, 'endcap')}; by pT group " +
                    ", ".join(f3(x) for x in OV[t][m]["pt"]) + f"{U[t]}." for m in keys)


OV_PLOT = ("1σ resolution of the {p} error, left against true |η| (0.2-wide bins, all pT), right per true-pT group (all |η|); log "
           "scale. Colour = method, dashed = sim hits, solid = reco hits of the same test tracks. {sample}")
SAMPLE = dict(z0="Prompt test tracks.", d0="Displaced test tracks (true d0 flat in ±2 mm).")
STEP1, STEP2 = "Step 1 · FastFit and the sim-trained nets, on reco hits", "Step 2 · the nets retrained on reco hits"

# ---------------------------------------------------------------- 1. title
s = prs.slides.add_slide(TITLE)
s.shapes.title.text = "Reco hits, from the start"
s.placeholders[1].text = "FastFit and the sim-trained nets on reco hits, then the same nets retrained on reco hits"
s.notes_slide.notes_text_frame.text = (
    "Every result in 'we need the hits' used sim hits: the exact Geant4 crossing points. Here the same 12,126 muon-gun test tracks "
    "(CMSSW 12_2_0_pre2 trackingNtuple) with the hits CMSSW reconstructs from them (Phase-2 outer-tracker clusters). Step 1: FastFit "
    "and the chosen FPGA nets of the previous deck, as trained on sim hits, on reco hits. Step 2: the same nets retrained on reco hits. "
    "Sources: fpga-config (sim nets and sim data); fpga-config/data_reco on lnx4555 (reco test data, copied to reco-final/data); "
    "phi-frame/runs10_reco on lnx4555 (retrained nets, predictions extracted by extract_reco_nets.py). All numbers from make_plots.py "
    "(plots/numbers.json).")

# ---------------------------------------------------------------- 2. 1 sigma resolution
SD = N["sigma_demo"]
s = slide("1σ resolution: half the central 68%", notes(
    "Top: the definition. Bottom: histogram of FastFit's d0 error (FastFit − true d0) on reco hits, 12,126 displaced test tracks. "
    "Left, linear scale over ±2 mm: the blue band runs from the 15.87th to the 84.13th percentile and holds the central 68% of tracks; "
    "the 1σ resolution is half its width. Right, log scale over ±2 cm: the same errors, showing the tails.",
    f"P15.87 = {SD['q16']:.0f} µm, P84.13 = {SD['q84']:+.0f} µm, 1σ resolution {SD['sigma']:.0f} µm; {100 * SD['inside']:.1f}% of tracks "
    f"inside the band. RMS {SD['rms'] / 1000:.1f} mm: on reco hits the tails dominate the RMS, so every number in this deck is the 1σ "
    "resolution. Units: d0 µm, z0 mm, φ mrad, pT % of the true pT, η 10⁻⁴. d0, φ, pT, η on the displaced copies (true d0 flat in "
    "±2 mm), z0 on the prompt copies, as in the previous deck."))
pic(s, "f_sigma.png", X0 + 1.2, 1.5, 9.0)
pic(s, "sigma_demo.png", X0 + 0.85, 2.25, 9.75)

# ---------------------------------------------------------------- step 1: FastFit, then the sim-trained nets, on reco hits
s = slide(f"FastFit on reco hits: z0 ×{rat('ff_reco', 'ff_sim', 'z0'):.0f}, d0 ×{rat('ff_reco', 'ff_sim', 'd0'):.1f}", notes(
    "1σ resolution of FastFit for the five track parameters, on sim hits (light grey) and on reco hits (dark grey) of the same tracks, "
    "all tracks and barrel (|η| < 0.9). Above each panel: reco ÷ sim, all tracks.",
    "Sim → reco, all (barrel, endcap): " + "; ".join(
        f"{PN[t]} {fv('ff_sim', t)} → {fv('ff_reco', t)} ({fv('ff_sim', t, 'barrel')} → {fv('ff_reco', t, 'barrel')}, "
        f"{fv('ff_sim', t, 'endcap')} → {fv('ff_reco', t, 'endcap')})" for t in T5) + "."))
tag(s, STEP1)
lo0 = min(rat("ff_reco", "ff_sim", t) for t in T5)
hi0 = max(rat("ff_reco", "ff_sim", t) for t in T5)
figure(s, "bars_ff.png", f"Same tracks, same fit: ×{lo0:.1f} to ×{hi0:.0f} worse on reco hits; d0 {fv('ff_sim', 'd0')} → "
                         f"{fv('ff_reco', 'd0')}, z0 {fv('ff_sim', 'z0')} → {fv('ff_reco', 'z0')}.", w=10.6)

s = slide(f"Sim-trained nets on reco hits: d0 {v('sim_sim', 'd0'):.0f} → {v('sim_reco', 'd0'):.0f} µm", notes(
    "The previous deck's chosen nets (16×16 for d0, 8×8 for the others, on FastFit + inner-hit fits; pT on FastFit + per-hit offsets), "
    "as trained on sim hits, fed the reco hits of the same tracks, nothing retrained. Bars: 1σ resolution, all tracks and barrel. "
    "Blue: the nets on sim hits; dark grey: FastFit on reco hits; orange: the same nets on reco hits. Above each panel: orange ÷ blue.",
    "All (barrel): " + "; ".join(f"{PN[t]} {fv('sim_sim', t)} → {fv('sim_reco', t)} ({fv('sim_sim', t, 'barrel')} → "
                                  f"{fv('sim_reco', t, 'barrel')}), FastFit reco {fv('ff_reco', t)} ({fv('ff_reco', t, 'barrel')})" for t in T5) +
    ". Fixed point, mean prediction of 3 seeds (42, 1337, 2024); FastFit, the inner-hit fits and the offsets computed from the reco hits."))
tag(s, STEP1)
lo1 = min(rat("sim_reco", "sim_sim", t) for t in T5)
hi1 = max(rat("sim_reco", "sim_sim", t) for t in T5)
beat = [PN[t] for t in T5 if T["sim_reco"][t]["all"] < T["ff_reco"][t]["all"]]
lose = [PN[t] for t in T5 if T["sim_reco"][t]["all"] >= T["ff_reco"][t]["all"]]
lose_b = [t for t in T5 if T["sim_reco"][t]["barrel"] >= T["ff_reco"][t]["barrel"]]
pic(s, "bars_simnet.png", X0 + (W0 - 9.6) / 2, 1.5, 9.6)
bullets(s, X0, 4.45, W0, [
    f"Same tracks, same trained nets: ×{lo1:.1f} to ×{hi1:.0f} worse than on sim hits. Against FastFit on reco hits, over all tracks: "
    f"better in {', '.join(beat)}" + (f"; worse in {', '.join(lose)}." if lose else "."),
    "In the barrel they lose to FastFit in " + ", ".join(
        f"{PN[t]} ({fv('sim_reco', t, 'barrel')} vs {fv('ff_reco', t, 'barrel')})" for t in lose_b) + "."], size=16, gap=True, h=1.4)

S1 = ("ff_sim", "sim_sim", "ff_reco", "sim_reco")
for t in T5:
    s = slide(f"{PN[t]}: {fv('sim_sim', t)} on sim hits, {fv('sim_reco', t)} on reco hits", notes(
        OV_PLOT.format(p=PN[t], sample=SAMPLE.get(t, SAMPLE["d0"])) + " Step 1: FastFit and the net trained on sim hits.",
        ov_notes(t, S1) + " Numbers: all / barrel (|η| < 0.9) / endcap; pT groups " + ", ".join(PTB) + " GeV."))
    tag(s, STEP1)
    figure(s, f"ov1_{t}.png", f"Trained on sim: {fv('sim_sim', t)} → {fv('sim_reco', t)} on reco hits (×{rat('sim_reco', 'sim_sim', t):.0f}); "
                              f"barrel {fv('sim_reco', t, 'barrel')}, FastFit on reco hits {fv('ff_reco', t, 'barrel')}.",
           w=11.2, y=1.45, size=16)

# ---------------------------------------------------------------- step 2: retrained on reco hits
s = slide(f"Retrained on reco hits: d0 {v('reco_reco', 'd0'):.0f} µm, ×{rat('reco_reco', 'sim_sim', 'd0'):.1f} sim", notes(
    "The same recipe (sizes, inputs, training, fixed point) retrained on reco hits. Bars: 1σ resolution, all tracks and barrel. Blue: "
    "the nets on sim hits; dark grey: FastFit on reco hits; orange: the sim-trained nets on reco hits; pink: the nets retrained on reco "
    "hits. Above each panel: pink ÷ blue.",
    "All (barrel): " + "; ".join(f"{PN[t]} {fv('reco_reco', t)} ({fv('reco_reco', t, 'barrel')}), trained on sim {fv('sim_reco', t)}, "
                                  f"FastFit reco {fv('ff_reco', t)} ({fv('ff_reco', t, 'barrel')}), sim hits {fv('sim_sim', t)}" for t in T5) +
    ". Retrained nets: phi-frame/runs10_reco, 10 seeds (11-20), per net the learning rate with the best mean holdout loss, then the "
    "mean prediction of the first 3 seeds; fixed point."))
tag(s, STEP2)
lo2 = min(rat("reco_reco", "sim_sim", t) for t in T5)
hi2 = max(rat("reco_reco", "sim_sim", t) for t in T5)
same_b = [t for t in T5 if T["reco_reco"][t]["barrel"] > 0.95 * T["ff_reco"][t]["barrel"]]
pic(s, "bars_retrained.png", X0 + (W0 - 9.6) / 2, 1.5, 9.6)
bullets(s, X0, 4.45, W0, [
    f"Better than the nets trained on sim, but still ×{lo2:.1f} to ×{hi2:.0f} worse than the nets on sim hits.",
    "In the barrel within 5% of FastFit in " + ", ".join(
        f"{PN[t]} ({fv('reco_reco', t, 'barrel')} vs {fv('ff_reco', t, 'barrel')})" for t in same_b) + "."], size=16, gap=True, h=1.4)

for t in T5:
    s = slide(f"{PN[t]} retrained: {fv('reco_reco', t)}, against {fv('sim_sim', t)} on sim hits", notes(
        OV_PLOT.format(p=PN[t], sample=SAMPLE.get(t, SAMPLE["d0"])) + " Step 2: adds the net retrained on reco hits (pink).",
        ov_notes(t, ("sim_sim", "ff_reco", "sim_reco", "reco_reco")) + " Numbers: all / barrel (|η| < 0.9) / endcap; pT groups " +
        ", ".join(PTB) + " GeV."))
    tag(s, STEP2)
    figure(s, f"ov2_{t}.png", f"Trained on reco: {fv('reco_reco', t)} (trained on sim {fv('sim_reco', t)}, FastFit {fv('ff_reco', t)}); "
                              f"barrel {fv('reco_reco', t, 'barrel')} vs FastFit {fv('ff_reco', t, 'barrel')}; "
                              f"×{rat('reco_reco', 'sim_sim', t):.0f} the net on sim hits.",
           w=11.2, y=1.45, size=16)

prs.save(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")
