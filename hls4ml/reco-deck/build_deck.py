"""Build 'reco hits - fall26.pptx': why reco hits lose to sim hits, the best any model can do with them, the pipeline we chose,
and whether better hits exist. Same template, layouts and helpers as hits-deck/build_deck.py ('d0 vs η - fall26.pptx' is the
template: same theme, fonts, slide size; its slides are dropped). One point per slide: the title says it, one figure shows it, a
takeaway line backs it up, a 'How to read' box says what the axes and colours are; the speaker notes say what the slide shows, then
the numbers. Plots and every quoted number come from make_plots.py (plots/numbers.json). Four narrated videos (animation-engine,
copied to videos/) are linked on the first slide of their part.

Needs python-pptx (not in the project venvs):
  python3 -m venv /tmp/pptxenv && /tmp/pptxenv/bin/pip install python-pptx pymupdf matplotlib
  /tmp/pptxenv/bin/python hls4ml/reco-deck/make_plots.py && /tmp/pptxenv/bin/python hls4ml/reco-deck/build_deck.py   # from outerML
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
OUT = HERE / "reco hits - fall26.pptx"
N = json.loads((PLOTS / "numbers.json").read_text())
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




T5 = ("d0", "z0", "phi", "pt", "eta")
T = N["table"]                              # sim, old, ours, net, limit -> param -> group (d0 um, z0 um, phi mrad, pT %, eta 1e-4)
UNIT = dict(d0="µm", z0="mm", phi="mrad", pt="%", eta="10⁻⁴")
PNAME = dict(d0="d0", z0="z0", phi="φ", pt="pT", eta="η")
DIG = dict(d0=1, z0=2, phi=3, pt=2, eta=1)
val = lambda row, p, g="all": T[row][p][g] / (1000 if p == "z0" else 1)
fmt = lambda p, x: f"{x:.3f}" if p == "z0" and x < 0.1 else f"{x:.{DIG[p]}f}"
fv = lambda row, p, g="all": fmt(p, val(row, p, g))
gain = lambda new, old: 100 * (1 - new / old)
LAD, RT, MS, L1, WD, CL, NNR, ST = N["ladder"], N["rates"], N["missing"], N["l1"], N["widths"], N["classes"], N["nn"], N["steps"]
pc = lambda x, d=1: f"{100 * x:.{d}f}%"
lad = lambda k, p, g="all": LAD[k][p][g] / (1000 if p == "z0" else 1)
PTG = ("pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf")
TT = N["tt"]
TT_ST, TT_CL = TT["stated"]["G + ttbar LUT"], TT["cls+fpga"]["G + ttbar LUT"]
STD = N["stated"]


def video(s, name, what):
    """link to the part's narrated video (videos/ next to the deck)"""
    tb = text(s, X0, 0.22, W0, 0.4, [(f"▶ video: videos/{name}.mp4 ({what})", "")], 12, BLUE, align=PP_ALIGN.RIGHT)
    tb.text_frame.paragraphs[0].runs[0].hyperlink.address = f"videos/{name}.mp4"


# ---------------------------------------------------------------- 1. title
s = prs.slides.add_slide(TITLE)
s.shapes.title.text = "Reco hits"
s.placeholders[1].text = ("why reconstructed hits lose to sim hits, the best any model can do with them, and the fit we propose for the FPGA")
s.notes_slide.notes_text_frame.text = (
    "Follows 'we need the hits'. Every number in that deck used sim hits (the exact Geant4 crossing points). Here the same 12,126 "
    "muon-gun test tracks (CMSSW 12_2_0_pre2) with the hits CMSSW actually reconstructs (Phase-2 outer-tracker clusters). Studies: "
    "reco/reco-why (why reco is worse: missing, merged and extra clusters, a hit-degradation ladder), reco/reco-hitmodel (per-class hit "
    "errors, Cramér-Rao limit), reco/reco-nn (nets on top of the fit), reco/l1-vs-offline/gun17 (official L1 tracks vs our fit, "
    "cluster widths, CMSSW 17_0_0). The reco-why, reco-hitmodel and reco-nn numbers were recomputed by independent checks with their own "
    "code (reco/verify-*), which also corrected several of the studies' claims; the gun17 L1 comparison was recomputed separately; the "
    "cluster-width study has no independent check. "
    "Four narrated videos in videos/: 1 why reco hits are worse, 2 the best possible, 3 our pipeline, 4 better hits and L1 stubs.")

# ---------------------------------------------------------------- 2. bottom line
s = slide(f"Reco hits: d0 {val('old', 'd0'):.0f} → {val('ours', 'd0'):.0f} µm, {100 * (T['ours']['d0']['all'] / T['limit']['d0']['all'] - 1):.0f}% above the limit",
          notes("Headline results on reco hits. Left: d0 1σ resolution of the old nets retrained on reco hits and of the new pipeline "
                "(robust weighted fit on the χ²-chosen clusters of both sensors, per-class hit errors, lookup table), all tracks, barrel "
                "below. Centre: the same for z0. Right: the Cramér-Rao limit for d0, the smallest 1σ any unbiased estimator can reach "
                "with these hits and multiple scattering (a reference: it bounds the variance of unbiased estimators). The new fit is within a "
                "few percent of it; the remaining gap to sim hits is mostly the binary strip readout, not missing or merged hits.",
                f"1σ resolution = (P84.13 − P15.87)/2 of estimate − truth (slide 3). d0, φ, pT, η on the displaced copies (true d0 flat "
                f"in ±2 mm), z0 on the prompt copies. d0: old nets {fv('old', 'd0')} → new {fv('ours', 'd0')} µm "
                f"({gain(T['ours']['d0']['all'], T['old']['d0']['all']):.0f}% better, 1 − new/old); barrel {fv('old', 'd0', 'barrel')} → "
                f"{fv('ours', 'd0', 'barrel')} µm. z0: {fv('old', 'z0')} → {fv('ours', 'z0')} mm "
                f"({gain(T['ours']['z0']['all'], T['old']['z0']['all']):.0f}%). Limit: d0 {fv('limit', 'd0')} µm, z0 {fv('limit', 'z0')} mm. "
                f"Sim-hit nets: d0 {fv('sim', 'd0')} µm, z0 {fv('sim', 'z0')} mm, far below the reco-hit limit."))
callout(s, X0, 2.0, 3.8, f"{val('old', 'd0'):.0f} → {val('ours', 'd0'):.0f} µm", [("d0, all tracks: old nets → new fit", "b")], BLUE, 34)
text(s, X0, 3.4, 3.6, 1.0, f"barrel {fv('old', 'd0', 'barrel')} → {fv('ours', 'd0', 'barrel')} µm", 16, DARK)
callout(s, X0 + 3.85, 2.0, 3.8, f"{fv('old', 'z0')} → {fv('ours', 'z0')} mm", [("z0, all tracks: old nets → new fit", "b")], BLUE, 34)
text(s, X0 + 3.85, 3.4, 3.6, 1.0, f"barrel {fv('old', 'z0', 'barrel')} → {fv('ours', 'z0', 'barrel')} mm", 16, DARK)
callout(s, X0 + 7.7, 2.0, 3.8, f"{fv('limit', 'd0')} µm", [("d0 limit (Cramér-Rao)", "b")], BLUE, 34)
text(s, X0 + 7.7, 3.4, 3.7, 1.0, f"sim-hit nets: {fv('sim', 'd0')} µm, out of reach", 16, DARK)
howto(s, "half the 16th-84th percentile range of (estimate − true value) over the 12,126 test tracks; σ for a Gaussian. "
         "Missing and merged hits are below 0.1% of the muons' hits: the gap to sim hits is mostly the binary strip readout.",
      y=4.55, h=1.55, size=17, label="1σ resolution: ",
      extra="d0: displaced test copies (true d0 flat in ±2 mm). z0: prompt copies. Barrel: |η| < 0.9. Old nets: the previous deck's "
            "nets retrained on reco hits. New fit: robust weighted fit + per-class hit errors + lookup table.")

# ---------------------------------------------------------------- 3. 1 sigma resolution
SD = N["sigma_demo"]
s = slide("1σ resolution: half the central 68%", notes(
    "Top: the definition. Bottom: histogram of the new fit's d0 error (estimate − true d0) on the 12,126 displaced test tracks. "
    "Left, linear scale over ±400 µm: the grey band runs from the 15.87th to the 84.13th percentile and holds the central 68% of "
    "tracks; the 1σ resolution is half its width. Right, log scale over ±3 mm: the same errors, showing the non-Gaussian tails "
    "(mostly low-pT tracks with large multiple scattering).",
    f"P15.87 = {SD['q16']:.1f} µm, P84.13 = {SD['q84']:+.1f} µm, 1σ resolution {SD['sigma']:.1f} µm; {100 * SD['inside']:.1f}% of tracks "
    f"inside the band. RMS {SD['rms']:.0f} µm: the tails dominate the RMS, so every number in this deck is the 1σ resolution. "
    "Units throughout: d0 µm, z0 mm, φ mrad, pT as a percent of the true pT, η in units of 10⁻⁴."))
pic(s, "f_sigma.png", X0 + 1.2, 1.5, 9.0)
pic(s, "sigma_demo.png", X0 + 0.85, 2.25, 9.75)
howto(s, "grey band: central 68% of the test tracks (15.87th to 84.13th percentile of the error). Equal to σ for a Gaussian; unlike "
         "the RMS, insensitive to the tails (right, log scale). Units: d0 µm, z0 mm, φ mrad, pT % of the true pT, η 10⁻⁴.")

# ---------------------------------------------------------------- 4. the gap
G = N["gap"]
s = slide("On reco hits the old nets lose ×5 to ×40", notes(
    "1σ resolution of the previous deck's nets for the five track parameters, all test tracks. Grey: trained and tested on sim hits. "
    "Pink: the same nets, same inputs and sizes, retrained and tested on reco hits. The ratio is written above each panel.",
    f"Sim → reco: d0 {fv('sim', 'd0')} → {fv('old', 'd0')} µm (×{G['d0']:.1f}), z0 {fv('sim', 'z0')} → {fv('old', 'z0')} mm "
    f"(×{G['z0']:.1f}), φ {fv('sim', 'phi')} → {fv('old', 'phi')} mrad (×{G['phi']:.1f}), pT {fv('sim', 'pt')} → {fv('old', 'pt')}% "
    f"(×{G['pt']:.1f}), η {fv('sim', 'eta')} → {fv('old', 'eta')} ×10⁻⁴ (×{G['eta']:.1f}). Same 12,126 tracks. Nets: d0 16×16, the "
    "others 8×8, FastFit + per-hit offsets as inputs, fixed point, 3-seed mean (reco-limits/limits.json: net_sim, net_reco)."))
figure(s, "gap.png", f"Same tracks, same nets: only the hits changed. z0 and η lose the most (×{G['z0']:.0f}, ×{G['eta']:.0f}).",
       "1σ resolution, all 12,126 test tracks, one panel per track parameter. Grey: old nets on sim hits; pink: the same nets "
       "retrained on reco hits. Above each panel: reco / sim.", w=10.6)

# ---------------------------------------------------------------- 5. missing and merged
mu, tt = RT["mu"], RT["tt"]
s = slide("Missing and merged hits: below 0.1% of hits", notes(
    "The professor's question: are the reco hits bad because hits are missing or merged? Table: per sim hit (first sim hit of the "
    "muon in each of 6 radius slots, as the nets use them), how often there is no cluster, a cluster shared with another particle, "
    "or more than one cluster; muon gun and ttbar with 200 pileup.",
    f"Missing: {MS['missing']} of {MS['simhits']:,} outer-tracker sim hits ({pc(MS['rate'], 3)}) have no cluster of any kind; "
    f"{MS['tracks_missing']} of {MS['tracks']:,} tracks ({pc(MS['tracks_missing'] / MS['tracks'], 2)}) lose a hit this way. Their "
    "median energy deposit is 13 keV against 93 keV for all sim hits: below threshold. The rate is flat in pT, radius and PS/2S. "
    "The old sim-hit nets used the same slots, so missing hits cannot explain the gap. "
    f"Merged (first cluster shared with another particle): muon gun {pc(mu['lower']['merged_first'], 3)} / "
    f"{pc(mu['upper']['merged_first'], 3)} (lower / upper sensor); ttbar PU200 {pc(tt['lower']['merged_first'], 2)} / "
    f"{pc(tt['upper']['merged_first'], 1)}, rising with pT. Extra clusters: {pc(mu['lower']['multi'])} / {pc(mu['upper']['multi'])} "
    f"of sim hits have more than one linked cluster; the first one is not the nearest in {pc(mu['lower']['wrong_first_given_multi'], 0)} "
    "of those (median 0.59 mm off when wrong). They make about 90% of the first clusters more than 5σ off. Cost in d0 (same fit): "
    f"first linked {lad('R2 first', 'd0'):.1f} µm, nearest {lad('R2 oracle', 'd0'):.1f} µm, chosen by the fit's χ² "
    f"{lad('R2 chosen', 'd0'):.1f} µm, so the χ² choice recovers "
    f"{100 * (lad('R2 first', 'd0') - lad('R2 chosen', 'd0')) / (lad('R2 first', 'd0') - lad('R2 oracle', 'd0')):.0f}% of the d0 cost "
    "(63% in z0). Caveat: the χ² choice picks among clusters linked to the muon's sim hit, not every cluster in the module."))
video(s, "1-why-reco-hits-are-worse", "the professor's question, 3:54")
table(s, X0, 1.6, W0, [
    ["per sim hit", "muon gun", "ttbar, 200 pileup"],
    ["no cluster at all [% of sim hits]", f"{pc(MS['rate'], 3)} ({MS['missing']} of {MS['simhits']:,})", "not measured"],
    ["tracks that lose a hit [% of tracks]", pc(MS['tracks_missing'] / MS['tracks'], 2), "not measured"],
    ["first cluster merged, lower / upper sensor [% of sim hits]", f"{pc(mu['lower']['merged_first'], 2)} / {pc(mu['upper']['merged_first'], 2)}",
     f"{pc(tt['lower']['merged_first'], 1)} / {pc(tt['upper']['merged_first'], 1)}"],
    ["more than one cluster, lower / upper [% of sim hits]", f"{pc(mu['lower']['multi'])} / {pc(mu['upper']['multi'])}",
     f"{pc(tt['lower']['multi'])} / {pc(tt['upper']['multi'])}"],
    ["first linked cluster not the nearest [% of sim hits]", f"{pc(mu['lower']['wrong_first'])} / {pc(mu['upper']['wrong_first'])}",
     f"{pc(tt['lower']['wrong_first'])} / {pc(tt['upper']['wrong_first'])}"],
], size=15, col_w=[5.45, 3.3, 2.7])
bullets(s, X0, 3.75, W0, [
    "Missing sim hits deposit little charge (median 13 keV against 93 keV): below the readout threshold.",
    f"Extra clusters cost d0 {lad('R2 first', 'd0'):.1f} µm against {lad('R2 oracle', 'd0'):.1f} µm with the nearest cluster; "
    f"choosing by the fit's χ² gives {lad('R2 chosen', 'd0'):.1f} µm."], size=17, h=1.2)
howto(s, "first sim hit of the muon per radius slot (as the nets use them), the clusters CMSSW links to it. Lower / upper: the two "
         "sensors of a module. Merged: the cluster is shared with another particle. Nearest: closest to the sim hit (needs truth).")

# ---------------------------------------------------------------- 6. the ladder
s = slide("Most of the loss is the strip readout", notes(
    "One robust weighted fit, applied to hits degraded one step at a time. Grey bars are emulations built from the exact sim hits: "
    "exact; each sim hit moved by a Gaussian draw with its reco hit's stated error matrix; each sim hit snapped to the binary "
    "half-strip grid (an idealised binary readout). Blue bars are CMSSW's real clusters: the one nearest the sim hit (needs truth, a "
    "reference only), the first one linked, and the one the fit's χ² chooses (what the FPGA can do).",
    f"All tracks, d0 µm / z0 mm: exact {lad('A', 'd0'):.1f} / {lad('A', 'z0'):.2f}; smear {lad('B', 'd0'):.1f} / {lad('B', 'z0'):.2f} "
    f"(×{lad('B', 'd0') / lad('A', 'd0'):.1f} in d0, ×{lad('B', 'z0') / lad('A', 'z0'):.1f} in z0); half-strip grid {lad('C1', 'd0'):.1f} / "
    f"{lad('C1', 'z0'):.2f}; nearest {lad('R2 oracle', 'd0'):.1f} / {lad('R2 oracle', 'z0'):.2f}; first linked {lad('R2 first', 'd0'):.1f} / "
    f"{lad('R2 first', 'z0'):.2f}; χ² choice {lad('R2 chosen', 'd0'):.1f} / {lad('R2 chosen', 'z0'):.2f}. Barrel d0: exact "
    f"{lad('A', 'd0', 'barrel'):.1f}, smear {lad('B', 'd0', 'barrel'):.1f}, grid {lad('C1', 'd0', 'barrel'):.1f}, first linked "
    f"{lad('R2 first', 'd0', 'barrel'):.1f}, χ² choice {lad('R2 chosen', 'd0', 'barrel'):.1f} µm. Over all tracks the real clusters do "
    "about as well as the smeared sim hits, but partly by cancellation: in the barrel and at high pT the real clusters are better "
    "than their stated errors (measured 17-23 µm across the strip against a stated 26-29 µm), while extra clusters and the flat "
    "along-strip cell cost at low pT and in z0. The exact-hit fit (53.7 µm) is above the sim-hit nets (35 µm) because the fit uses "
    "the reco errors as weights and no scattering model. The grid step is a bound: module frames were idealised. Real vs smeared, "
    "d0: −20% in the barrel, −32% at pT ≥ 135 GeV, +4% at 0-30 GeV (verify-why). The χ²-chosen clusters are 14% above the ideal grid in "
    "d0 and 8% in z0: extra clusters and the flat along-strip cell, which the reconstruction cannot remove."))
figure(s, "ladder.png", f"Smearing exact hits with the stated reco errors costs ×{lad('B', 'd0') / lad('A', 'd0'):.1f} in d0 and "
                        f"×{lad('B', 'z0') / lad('A', 'z0'):.1f} in z0. The χ²-chosen clusters are "
                        f"{100 * (lad('R2 chosen', 'd0') / lad('C1', 'd0') - 1):.0f}% (d0) and {100 * (lad('R2 chosen', 'z0') / lad('C1', 'z0') - 1):.0f}% (z0) "
                        "above an ideal binary readout.",
       "1σ resolution of the same robust weighted fit, all 12,126 test tracks; d0 left, z0 right. Grey: sim hits, degraded by hand. "
       "Blue: the real reco clusters. Real vs smeared agree over all tracks partly by cancellation: real hits are better in the barrel, "
       "worse at low pT.", w=10.6)

# ---------------------------------------------------------------- 7. z information
ZI = N["zinfo"]
s = slide("z0 and η come almost only from the macro-pixels", notes(
    "Refits with one sensor class's along-strip coordinate removed (its along-strip error set very large). Bars: the share of the "
    "z0 (left) and η (right) information lost, 1 − (σ_full / σ_removed)², per |η| region. The PS macro-pixels (1.5 mm long) carry "
    "nearly all of it; the strips (2.35 cm PS, 5 cm 2S) carry none.",
    f"z0 information lost without the macro-pixels: {pc(ZI['z0']['barrel']['no PS-p'], 0)} (|η| < 0.9), "
    f"{pc(ZI['z0']['|eta| 0.9-1.5']['no PS-p'], 0)} (0.9-1.5), {pc(ZI['z0']['|eta| >= 1.5']['no PS-p'], 0)} (≥ 1.5). η: "
    f"{pc(ZI['eta']['barrel']['no PS-p'], 0)}, {pc(ZI['eta']['|eta| 0.9-1.5']['no PS-p'], 0)}, {pc(ZI['eta']['|eta| >= 1.5']['no PS-p'], 0)}. "
    "At 0.9-1.5 the remaining 22% is not attributable to any single sensor class. Values within ±5% of zero are statistical "
    "noise. Along the strip a binary hit measures length/√12: 2S 1.45 cm, PS strip 0.68 cm, macro-pixel 0.042 cm (stated errors; the "
    "measured spreads agree). This is why z0 and η lose ×8 and ×7 between exact and smeared hits (slide 6)."))
figure(s, "zinfo.png", "A strip measures z only to its length/√12: 2S 1.45 cm, PS strip 0.68 cm, PS macro-pixel 0.042 cm.",
       "each bar: refit with one sensor class's along-strip coordinate removed; share of the z0 (left) or η (right) information "
       "lost, 1 − (σ with all / σ without)². Per |η| region; all test tracks.", w=10.6)

# ---------------------------------------------------------------- 8. Cramer-Rao
s = slide("Best possible with these hits: Cramér-Rao", notes(
    "The Cramér-Rao limit: for each track, the Fisher information I = Jᵀ V⁻¹ J, with J the derivatives of the predicted hit positions "
    "m_i with respect to the five track parameters θ_k, and V the hit covariance: each hit's error matrix (the per-class errors of "
    "slide 13) plus multiple scattering, correlated between layers. No unbiased estimator, fit or net, can have a variance below "
    "(I⁻¹)_kk. The deck compares a 1σ resolution (a quantile) of bias-corrected estimators, so the limit is a reference, not a hard "
    "floor: the fit's pT at 65-135 GeV (0.95-0.97 of it) and the 16×16 net's d0 (0.99) sit slightly below it. The table gives the 1σ over the 12,126 test tracks of that per-track limit, next to the new fit, the old nets on reco "
    "hits and the sim-hit nets.",
    f"Limit / new fit + table (ratio): d0 {fv('limit', 'd0')} / {fv('ours', 'd0')} µm ({T['ours']['d0']['all'] / T['limit']['d0']['all']:.2f}), "
    f"z0 {fv('limit', 'z0')} / {fv('ours', 'z0')} mm ({T['ours']['z0']['all'] / T['limit']['z0']['all']:.2f}), φ {fv('limit', 'phi')} / "
    f"{fv('ours', 'phi')} mrad ({T['ours']['phi']['all'] / T['limit']['phi']['all']:.2f}), pT {fv('limit', 'pt')} / {fv('ours', 'pt')}% "
    f"({T['ours']['pt']['all'] / T['limit']['pt']['all']:.2f}), η {fv('limit', 'eta')} / {fv('ours', 'eta')} ×10⁻⁴ "
    f"({T['ours']['eta']['all'] / T['limit']['eta']['all']:.2f}). Caveat: the limit assumes Gaussian hit errors. Binary hits have "
    "box-shaped errors, so it bounds estimators that use each hit's variance; a nonlinear method could in principle do slightly "
    f"better. The 16×16 net on the fit outputs reaches d0 {fv('net', 'd0')} µm, {T['net']['d0']['all'] / T['limit']['d0']['all']:.2f} of "
    "the limit, inside the ±1.8% statistical noise of a single 1σ on 12,126 tracks (bootstrap). With measured per-module errors "
    f"(reco-limits) the limit is d0 {N['limit_cal_ms']['d0']:.1f} µm; with the stated errors {N['limit_stated_ms']['d0']:.1f} µm. "
    "Sources: reco-hitmodel/crlb.py, crlb_summary.json."))
video(s, "2-best-possible", "the Cramér-Rao limit, 3:16")
pic(s, "f_crlb.png", X0 + 2.0, 1.65, 7.4)
table(s, X0, 2.6, W0, [["", "Cramér-Rao limit", "new fit + table", "fit / limit", "old nets, reco hits", "old nets, sim hits"]] + [
    [f"{PNAME[p]} [{UNIT[p] if p != 'pt' else '% of true pT'}]", fv("limit", p), fv("ours", p),
     f"{T['ours'][p]['all'] / T['limit'][p]['all']:.2f}", fv("old", p), fv("sim", p)] for p in T5], size=15,
      col_w=[2.45, 1.9, 1.85, 1.35, 2.0, 1.9])
howto(s, "m_i: predicted hit positions; θ_k: the five track parameters; V: hit covariance, each hit's error matrix plus multiple "
         "scattering. σ_k cannot go below √(I⁻¹)_kk for any unbiased estimator. Table: 1σ over the 12,126 test tracks, all tracks.",
      extra="A reference, not a hard floor: it assumes Gaussian hit errors (binary hits are box-shaped) and bounds the variance of unbiased "
            "estimators, while the table compares 1σ resolutions of bias-corrected ones.")

# ---------------------------------------------------------------- 9. limit vs pT
r = {g: T["ours"]["d0"][g] / T["limit"]["d0"][g] for g in PTG}
s = slide("From 30 GeV the fit is at most 13% above the limit", notes(
    "1σ resolution per pT group for the five track parameters (log scale): old nets on sim hits (grey), the same nets retrained on reco "
    "hits (pink), the new fit + table on reco hits (blue), and the Cramér-Rao limit on reco hits (dashed).",
    "d0 µm, limit / new fit per pT group: " + ", ".join(f"{g[3:]} GeV {T['limit']['d0'][g]:.1f} / {T['ours']['d0'][g]:.1f}" for g in PTG) +
    f". The fit is {100 * (r['pT 0-30'] - 1):.0f}% above the limit below 30 GeV (the lookup table corrects energy loss and scattering "
    f"only on average) and {100 * (min(r[g] for g in PTG[1:]) - 1):.0f}-{100 * (max(r[g] for g in PTG[1:]) - 1):.0f}% above it from 30 GeV. "
    "Where the blue line touches or crosses the dashed one (pT, 65-135 GeV) the difference is inside the statistical noise "
    "(about ±2-4% per group, bootstrap). Fit ÷ limit from 30 GeV: d0 1.00-1.05, pT 0.95-1.02, z0 1.06-1.13, φ 1.02-1.10, η 1.01-1.11; "
    "below 30 GeV: d0 1.08, pT 1.13, z0 1.19, η 1.21, φ 1.26. The sim-hit nets are 2-5.5× below the reco limit in d0 and far below it "
    "in z0 and η."))
figure(s, "limit.png", f"d0 at most {100 * (max(r[g] for g in PTG[1:]) - 1):.0f}% above "
                       f"the limit from 30 GeV; below 30 GeV d0 {100 * (r['pT 0-30'] - 1):.0f}%, z0, φ and η 19-26% above it.",
       "1σ resolution per pT group (log scale); one panel per track parameter. Grey: old nets on sim hits. Pink: the same nets "
       "retrained on reco hits. Blue: the new fit + table. Dashed: Cramér-Rao limit with reco hits.", w=11.2)

# ---------------------------------------------------------------- 10. the pipeline
s = slide("The pipeline: four fixed-length steps", notes(
    "The fit we propose for the FPGA, left to right. Every step has a fixed number of operations, so the latency is fixed. Under each "
    "box: why the step is there, with its measured effect on d0 (all tracks).",
    f"(1) Hits: per track, in each of 6 radius slots, the clusters on both sensors of the module (upper detId = lower + 1), each with "
    f"its position and error matrix; the error comes from a 27-entry table indexed by module type and width parity (slide 13). Lower "
    f"sensor only: d0 {lad('DL', 'd0'):.1f} µm against {lad('R2 first', 'd0'):.1f} µm with both. (2) Choice: where a sim hit has several "
    f"candidate clusters, fit once and keep the one with the smallest χ²: {lad('R2 first', 'd0'):.1f} → {lad('R2 chosen', 'd0'):.1f} µm. "
    "(3) Robust weighted fit: 2 Gauss-Newton steps with each hit's full error matrix, drop the hit with the largest χ², 1 more step; "
    f"within 1% of the converged fit. (4) Correction: a lookup table of the median bias per charge × |η| × curvature bin (0 DSP): "
    f"{N['nolut']['d0']['all']:.1f} → {fv('ours', 'd0')} µm; or a 16×16 net on the 14 fit outputs: {fv('net', 'd0')} µm. Cost: fit about "
    "1,100 DSP for both sensors (a multiply count at 22 tracks per 108 clocks, not synthesised); table 0 DSP; net 105 DSP per "
    "parameter (formula, not synthesised)."))
video(s, "3-our-pipeline", "each step and why, 4:21")
steps_ = [("Hits + class errors", "both sensors, 6 slots;\nerror from width parity", f"lower only: {lad('DL', 'd0'):.0f} µm\nboth: {lad('R2 first', 'd0'):.0f} µm"),
          ("Choose clusters", "smallest χ² of\na first fit", f"{lad('R2 first', 'd0'):.1f} → {lad('R2 chosen', 'd0'):.1f} µm"),
          ("Robust weighted fit", "2 Gauss-Newton steps,\ndrop worst hit, 1 step", "≈ 1,100 DSP\n(multiply count)"),
          ("Correct", "lookup table (0 DSP)\nor 16×16 net (105 DSP)", f"{N['nolut']['d0']['all']:.0f} → {val('ours', 'd0'):.0f} µm (table)\n→ {val('net', 'd0'):.0f} µm (net)")]
bw, gap_ = 2.45, 0.55
for i, (head, body, why) in enumerate(steps_):
    x = X0 + i * (bw + gap_)
    box(s, x, 1.75, bw, 1.75, [[(head, "b")]] + [[(ln, "")] for ln in body.split("\n")], BLUE, size=15)
    text(s, x, 3.6, bw, 1.0, [[(ln, "")] for ln in why.split("\n")], 15, DARK, align=PP_ALIGN.CENTER)
    if i < 3:
        arrow(s, x + bw + 0.05, 2.4)
bullets(s, X0, 4.6, W0, [
    "Every step has a fixed number of operations: fixed latency on the FPGA.",
    f"Result: d0 {fv('ours', 'd0')} µm (table) or {fv('net', 'd0')} µm (net), against a limit of {fv('limit', 'd0')} µm."], size=17, h=1.0)
howto(s, "blue boxes: the steps, left to right; below each, its measured effect on the d0 1σ resolution (all test tracks) or its "
         "cost. DSP: FPGA multiplier blocks, counted from the multiplies, not from synthesis.")

# ---------------------------------------------------------------- 11. step by step
s = slide(f"d0 step by step: {val('old', 'd0'):.0f} → {val('ours', 'd0'):.0f} µm", notes(
    "d0 1σ resolution on reco hits, all test tracks, for FastFit, the old nets retrained on reco hits, and the pipeline built up one "
    "step at a time (each blue bar adds one step to the bar above it). Green: the lookup table replaced by a 16×16 net. Dashed: the "
    "Cramér-Rao limit with the per-class hit errors.",
    f"FastFit {ST['FastFit']:.1f}; old nets {ST['old nets, retrained']:.1f}; robust fit on the first clusters {ST['robust fit, first clusters']:.1f}; "
    f"+ χ² choice {ST['+ cluster chosen by χ²']:.1f}; + table {ST['+ lookup table']:.1f}; + per-class errors {ST['+ per-class hit errors']:.1f}; "
    f"net instead of table {ST['table → 16×16 net']:.1f} µm; limit {T['limit']['d0']['all']:.1f} µm. The table rows use a table from 48k "
    "training fits; with the 200k-row table of the earlier study the stated-error row is 97.0 µm (same). The net is the mean of 3 seeds."))
figure(s, "steps.png", f"The fit and the cluster choice do most of it: old nets {ST['old nets, retrained']:.0f} → "
                       f"{ST['+ cluster chosen by χ²']:.0f} µm before any correction.",
       "d0 1σ resolution on reco hits, all 12,126 test tracks. Grey, pink: references. Blue: the pipeline, each bar adds one step "
       "to the bar above. Green: the table replaced by a 16×16 net. Dashed: Cramér-Rao limit.", w=10.4)

# ---------------------------------------------------------------- 12. why a fit
NA = N["nets_all"]
s = slide("Why a fit and not a net on the hits", notes(
    "Table: the old nets (on FastFit + per-hit offsets) against the fit, on the same reco hits; a very large net on the fit outputs "
    "plus every per-hit feature; and the fit with a table or a 16×16 net. The fit's advantage is the per-hit weighting: a reco hit "
    "is 15 to 560 times more precise across the strip than along it, and the fit uses each hit's error matrix.",
    f"All tracks. The 256×128 net on all inputs (fit outputs + per-hit residuals, parity, class errors, angle) gives d0 "
    f"{NA['256x128|all']['d0']:.1f} µm, no better than the 16×16 on the fit outputs alone ({NA['16x16|fit']['d0']:.1f}). Per-hit inputs "
    "raise the hold-out loss (overfitting: about 44k distinct training tracks, each about 7 times). Ratio across/along the strip: "
    "macro-pixel 29 µm / 0.42 mm (×15), PS strip 29 µm / 6.8 mm (×240), 2S 26 µm / 14.5 mm (×560). DSP: formula at 22 tracks per "
    "108 clocks, not synthesised."))
table(s, X0, 1.6, W0, [
    ["reco hits, all tracks", "d0 [µm]", "z0 [mm]", "φ [mrad]", "pT [% of true pT]", "η [10⁻⁴]", "DSP"],
    ["FastFit"] + [fmt(p, N['fastfit_reco'][p]['all'] / (1000 if p == 'z0' else 1)) for p in T5] + ["–"],
    ["old nets on FastFit + hit offsets"] + [fv("old", p) for p in T5] + ["–"],
    ["256×128 net, fit outputs + all hit features"] + [fmt(p, NA['256x128|all'][p] / (1000 if p == 'z0' else 1)) for p in T5] + ["18,722"],
    ["fit + table"] + [fv("ours", p) for p in T5] + ["≈ 1,100 + 0"],
    ["fit + 16×16 net"] + [fv("net", p) for p in T5] + ["≈ 1,100 + 105 per param."],
], size=15, col_w=[3.55, 0.95, 0.95, 1.0, 1.85, 0.95, 2.2])
bullets(s, X0, 3.95, W0, [
    "A reco hit is 15 to 560 times more precise across the strip than along it; the fit weights every hit by its error matrix.",
    "Nets on hit coordinates do not reach that weighting; nets on the fit outputs gain 2-3%; per-hit features add at most 2% (pT, z0)."],
    size=17, h=1.3)
howto(s, "1σ resolution on reco hits, all 12,126 test tracks. Old nets: the previous deck's nets retrained on reco hits. DSP: "
         "multiplier blocks from the multiply count (22 tracks per 108 clocks), not synthesis; the fit is ≈ 1,100 for both sensors.")

# ---------------------------------------------------------------- 13. width parity
gl = lambda p: gain(T["ours"][p]["all"], STD[p]["all"])
s = slide(f"Hit errors by width parity: d0 −{gl('d0'):.1f}%", notes(
    "The professor's second point: other hit characteristics. The file has no cluster width or charge, but a cluster's centre sits on "
    "the half-strip grid: on a strip centre for odd widths (mostly 1 strip), on a strip boundary for even widths (mostly 2). The grid "
    "phase is the Lorentz half-drift predicted from geometry and the field (within 0.008 pitch for every module). Bars: measured hit "
    "error across the strip per parity class, next to the stated pitch/√12.",
    "Measured on training tracks, clusters with a single candidate, rms within ±100 µm: " + "; ".join(
        f"{g}: odd {CL[g]['odd']['rms100']:.1f} µm ({CL[g]['odd']['share']:.0f}%), even {CL[g]['even']['rms100']:.1f} µm "
        f"({CL[g]['even']['share']:.0f}%), stated {CL[g]['odd']['stated']:.1f}" for g in CL) +
    ". Endcap even-width clusters: a two-Gaussian fit puts about 85% of them in a narrow component (σ 4.5 µm 2S, 3.6 µm PS), with a tail to 80 µm. Refit with these per-class errors (FPGA view: the upper "
    "sensor's parity only where the stub bend is exact, about 70% of stubs): " + ", ".join(
        f"{PNAME[p]} {fmt(p, STD[p]['all'] / (1000 if p == 'z0' else 1))} → {fv('ours', p)} (−{gl(p):.1f}%)" for p in T5) +
    ", all with the same 48k-row table. Against the 200k-row table of the earlier study the z0 and φ gains shrink to 0.3-0.4%. Paired "
    "bootstrap (verify-hitmodel), 68% interval: d0 ratio 0.977 [0.970, 0.987]. On ttbar PU200 (pT mostly below 30 GeV, scattering dominates) it does not help: d0 "
    f"{TT_ST['d0']['all']:.0f} → {TT_CL['d0']['all']:.0f} µm, z0 {TT_ST['z0']['all'] / 1000:.2f} → {TT_CL['z0']['all'] / 1000:.2f} mm. "
    "Cost: a 27-entry table, no extra DSP. FPGA availability is not settled: the lower-sensor parity is the last bit of the stub's "
    "half-strip position (not verified bit-exactly through the DTC frame); in CMSSW 17_0_0 the back-end bend keeps the upper-sensor "
    "parity for only 62% of stubs (2S 70%, PS 58%), against the 70% this refit assumed."))
figure(s, "classes.png", f"The stated pitch/√12 is 1.1-2.0× too large. Per-class errors: d0 −{gl('d0'):.1f}%, pT −{gl('pt'):.1f}%, "
                         f"η −{gl('eta'):.1f}% (1 − new/old); no gain on ttbar.",
       "measured hit error across the strip (rms within ±100 µm, cluster − sim hit) per module group and width parity; under each "
       "value the class's share of the group's hits. Grey: the error CMSSW states. Parity: from the cluster position on the half-strip grid.",
       w=10.4)

# ---------------------------------------------------------------- 14. nets on top
nr = lambda p, g="all": NNR[p]["ratio"][g]
s = slide("A 16×16 net instead of the table: 2-3% more", notes(
    "Ratio of the 1σ resolution of a 16×16 net on the fit's 14 outputs to the class-error fit + table, per pT group, for d0, φ, pT "
    "and z0. Below 1: the net is better. Error bars: paired bootstrap over the test tracks (±1 standard deviation).",
    "All tracks: " + ", ".join(f"{PNAME[p]} {nr(p):.3f} ± {NNR[p]['sd']['all']:.3f}" for p in ("d0", "phi", "pt", "z0")) +
    f". Below 30 GeV: d0 {nr('d0', 'pT 0-30'):.3f} ± {NNR['d0']['sd']['pT 0-30']:.3f}, φ {nr('phi', 'pT 0-30'):.3f}: the table corrects "
    "energy loss and scattering only on average. Fixed point (ap_fixed 18 bit) is within 0.5% of float; 105 DSP per parameter. "
    "Adding per-hit inputs (residuals, parity, class errors, angle) does not help d0 or φ: d0 0.99-1.01 with residuals, worse with all "
    "features; against residual-only nets the hit features help pT by about 2% and z0 by about 1.5%; the 256×128 ceiling is no better. Caveats: this input set and size were picked after seeing test results among "
    "4 sizes × 5 input sets (16×16 is also the size the previous deck chose); z0 against the plain fit (no table, which makes z0 "
    "slightly worse) gains 0-1.5%; for prompt tracks a beam-line constraint gives z0 1.29 mm, better than any net."))
figure(s, "nn.png", f"d0 −{100 * (1 - nr('d0')):.1f}%, φ −{100 * (1 - nr('phi')):.1f}%, pT −{100 * (1 - nr('pt')):.1f}% overall; "
                    f"d0 −{100 * (1 - nr('d0', 'pT 0-30')):.0f}% below 30 GeV. Per-hit inputs do not help d0 or φ.",
       "1σ resolution of the 16×16 net on the 14 fit outputs divided by that of the fit + table; below 1: the net is better. Points: "
       "mean of 3 seeds; bars: ±1 sd, paired bootstrap of the test tracks. Left of the line: all tracks.", w=10.4)

# ---------------------------------------------------------------- 15. L1 stubs
B, E = L1["barrel"], L1["endcap"]
k = ("official L1 tracks", "our fit, same raw stubs", "+ Lorentz-drift correction", "+ bend as a measurement", "offline clusters, both sensors")
s = slide(f"Barrel L1 stubs lose ×{B[k[0]]['d0'] / B[k[3]]['d0']:.0f} to two missing corrections", notes(
    "Are there better hits than the file's? The clustering (Phase2StripCPE) is unchanged from 12_2 to 17_0. The L1 track trigger "
    "uses stubs: the same clusters paired across the two sensors, sent as a half-strip position and a bend. CMSSW 17_0_0 muon gun, "
    "the same muons in every row, pT ≥ 135 GeV, free d0. Bars: d0 1σ resolution in the barrel (left) and endcap (right).",
    "Barrel, d0 µm / φ mrad / pT %: " + "; ".join(f"{lab} {B[lab]['d0']:.1f} / {B[lab]['phi']:.3f} / {B[lab]['pt']:.2f}" for lab in k) +
    ". Endcap: " + "; ".join(f"{lab} {E[lab]['d0']:.1f} / {E[lab]['phi']:.3f} / {E[lab]['pt']:.1f}" for lab in k) +
    f". On the same raw stubs the official fit is {100 * (1 - B[k[0]]['d0'] / B[k[1]]['d0']):.0f}% better than ours in the barrel ({B[k[0]]['d0']:.0f} vs {B[k[1]]['d0']:.0f} µm) and "
    f"{100 * (E[k[0]]['d0'] / E[k[1]]['d0'] - 1):.0f}% worse in the endcap. CMSSW code read (cms-sw master): no Lorentz-drift correction "
    "found in the L1 chain (L1TStub::lorentzcor has no caller), and no bend in the Kalman-filter fit; whether alignment or stub offsets "
    "absorb the drift is not confirmed. The drift shifts a cluster by up to about 39 µm (2S) and 27 µm (PS); uncorrected, the median "
    "offsets are −15 to −33 µm (17_0_0). The simulation uses tan θ_L = 0.07 per tesla, 1.75-2.3× the measured sensor values, so the "
    "gain on real data is likely smaller. In the endcap the two corrections give ×1.5, not ×3. Beam-constrained barrel pT: official 3.5%, Lorentz-corrected stubs + bend 1.34%. Open: the offline-cluster "
    f"rows degrade with |η| inside the barrel (not yet understood). Muons per region: barrel {N['l1_n']['barrel']}, endcap {N['l1_n']['endcap']}."))
video(s, "4-better-hits-l1-stubs", "L1 stubs and cluster width, 3:28")
figure(s, "l1.png", f"Barrel: correct the Lorentz drift and use the bend, and d0 goes {B[k[0]]['d0']:.0f} → {B[k[3]]['d0']:.0f} µm "
                    f"(1 − new/old = {gain(B[k[3]]['d0'], B[k[0]]['d0']):.0f}%) in simulation, as good as the offline clusters.",
       "d0 1σ resolution, CMSSW 17_0_0 muon gun, pT ≥ 135 GeV, the same muons in every row. Orange: official L1 tracks and our fit on "
       "the same raw stubs. Blue: the stubs corrected. Red: the offline clusters our 12_2 study uses.", w=10.6)

# ---------------------------------------------------------------- 16. cluster width
w2s, wpp = WD["2S"]["s68"], WD["PS-p (macro-pixel)"]["s68"]
s = slide("Cluster width sets the hit error", notes(
    "CMSSW 17_0_0 muon gun (no pileup), each muon crossing matched to the nearest cluster on the sensor. Left: share of clusters per "
    "width. Right: 1σ resolution across the strip per width (log scale), after the Lorentz correction; dashed: pitch/√12.",
    f"2S: width 1 {w2s[0]:.1f} µm, 2 {w2s[1]:.1f}, 3 {w2s[2]:.0f}, 4 {w2s[3]:.0f}, ≥5 {w2s[4]:.0f} µm. PS macro-pixel: {wpp[0]:.1f}, "
    f"{wpp[1]:.1f}, {wpp[2]:.0f}, {wpp[3]:.0f}, {wpp[4]:.0f} µm. 2S one-strip share: {pc(N['widths_2S_flat_endcap_w1'][0], 0)} in the "
    f"flat barrel, {pc(N['widths_2S_flat_endcap_w1'][1], 0)} in the endcap (the Lorentz drift spreads barrel charge over two strips). "
    "Test beam, 2S at 0 T (arXiv:2205.00961): one-strip 22.7 µm, two-strip 7.0 µm. Knowing the full width would shrink the per-hit "
    "error by 8-10%; parity alone by 0.5-3%, which matches the small refit gain of slide 13. The stub word carries the half-strip "
    "address (its last bit is the width parity: 100% of 2S, 99.8% of PS stubs) but no width; clusters wider than 4 strips are "
    "dropped from stubs (WidthCut 4)."))
figure(s, "widths.png", f"Two-strip clusters are 1.3-2.4× more precise than one-strip ones; 3 strips or more (1-2% of clusters) "
                        "are 2-9× worse than pitch/√12. The stub carries only the parity.",
       "CMSSW 17_0_0 muon gun, cluster − muon crossing across the strip. Left: share of clusters per width. Right: 1σ resolution per "
       "width (log scale); dashed and dotted: pitch/√12 for 100 and 90 µm pitch.", w=10.6)

# ---------------------------------------------------------------- 17. where we stand
g2 = lambda row, p: f"{fv(row, p)} ({fv(row, p, 'barrel')})"
s = slide("Where we stand, all five parameters", notes(
    "1σ resolution for the five track parameters, all tracks with the barrel (|η| < 0.9) in brackets, on the same 12,126 test tracks. "
    "Per pT group: slide 9 (plot) and plots/numbers.json (table).",
    "Columns: old nets on sim hits (the previous deck); the same nets retrained on reco hits; the new fit + table; the new fit + "
    "16×16 net; the Cramér-Rao limit on reco hits. Old nets → fit + table, all tracks (1 − new/old): " +
    ", ".join(f"{PNAME[p]} {gain(T['ours'][p]['all'], T['old'][p]['all']):.0f}%" for p in T5) + "."))
table(s, X0, 1.6, W0, [["all tracks (barrel)", "old nets, sim hits", "old nets, reco hits", "fit + table, reco", "fit + 16×16 net, reco",
                        "limit, reco"]] +
      [[f"{PNAME[p]} [{UNIT[p] if p != 'pt' else '% of true pT'}]"] + [g2(r_, p) for r_ in ("sim", "old", "ours", "net", "limit")]
       for p in T5], size=15, col_w=[2.3, 1.85, 1.9, 1.8, 1.95, 1.65])
bullets(s, X0, 3.65, W0, [
    "On reco hits the new fit halves every parameter against the old nets and sits within 2-15% of the limit.",
    f"The sim-hit numbers are out of reach: the reco limit is {T['limit']['d0']['all'] / T['sim']['d0']['all']:.1f}× the sim-hit nets in d0."],
    size=17, h=1.2)
howto(s, "1σ resolution; all 12,126 test tracks, the barrel (|η| < 0.9) in brackets. d0, φ, pT, η on the displaced copies, z0 on the "
         "prompt copies. Limit: Cramér-Rao with the per-class hit errors and multiple scattering.")

# ---------------------------------------------------------------- 18. what to build
s = slide("What to build, and what is left", notes(
    "The proposal for the FPGA, then the open items in order of expected value.",
    "Fit cost about 1,100 DSP for both sensors (multiply count, not synthesised); table 0 DSP; net 105 DSP per parameter. z0 is "
    f"{100 * (T['ours']['z0']['all'] / T['limit']['z0']['all'] - 1):.0f}% above its limit, φ "
    f"{100 * (T['ours']['phi']['all'] / T['limit']['phi']['all'] - 1):.0f}%, η {100 * (T['ours']['eta']['all'] / T['limit']['eta']['all'] - 1):.0f}%; "
    "d0 and pT 2-4%. The χ² choice picks among the clusters linked to the muon's sim hit; in ttbar PU200 a truth-seeded road study "
    "(reco-pipeline) found pileup worsens the d0, φ and pT 1σ resolution by 2-4% (relative) below 5 GeV and nothing consistent above."))
bullets(s, X0, 1.6, W0, [
    [("Build: ", "b"), ("robust weighted fit on the χ²-chosen clusters of both sensors, per-class hit errors (27-entry table), "
                        "lookup table (0 DSP) or a 16×16 net (105 DSP per parameter). Fit ≈ 1,100 DSP, not yet synthesised.", "")],
    [("For the real L1 input: ", "b"), (f"correct the Lorentz drift per module and use the bend as a measurement: barrel d0 at high "
                                        f"pT {B[k[0]]['d0']:.0f} → {B[k[3]]['d0']:.0f} µm in simulation (its Lorentz angle is 1.75-2.3× the measured one).", "")],
    [("Left on the table: ", "b"), (f"z0 {100 * (T['ours']['z0']['all'] / T['limit']['z0']['all'] - 1):.0f}%, φ "
                                    f"{100 * (T['ours']['phi']['all'] / T['limit']['phi']['all'] - 1):.0f}%, η "
                                    f"{100 * (T['ours']['eta']['all'] / T['limit']['eta']['all'] - 1):.0f}% above the limit; d0, pT 2-4%.", "")],
    [("More per hit needs new data: ", "b"), ("full cluster width would shrink the per-hit error 8-10%; the stub word carries "
                                              "only its parity, and no charge.", "")],
    [("Validate: ", "b"), ("ttbar with 200 pileup and every cluster in the module window as a candidate; the open |η| trend of "
                           "the 17_0_0 offline-cluster fits.", "")],
], size=18, gap=True, h=4.5)

prs.save(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")
