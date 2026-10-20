"""Build 'small NN for FPGA - fall26.pptx' in the layout of 'd0 vs η - fall26.pptx' (used as the template:
same theme, fonts, slide size; its slides are dropped). Plots come from make_deck_plots.py.

Needs python-pptx (not in the project venvs):
  python3 -m venv /tmp/pptxenv && /tmp/pptxenv/bin/pip install python-pptx
  /tmp/pptxenv/bin/python hls4ml/deck/build_deck.py      # from outerML
"""
import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
TEMPLATE = Path.home() / "Library/CloudStorage/OneDrive-Personal/d0 vs η - fall26.pptx"
OUT = HERE / "small NN for FPGA - fall26.pptx"
RES = HERE.parents[1] / "small-NN" / "z0d0_64x64" / "results"
DATA = "filtered_particles_noEta.csv"
STATS = json.loads((PLOTS / "stats.json").read_text())

prs = Presentation(TEMPLATE)
for sld in list(prs.slides._sldIdLst):  # keep theme/master/layouts, drop the old slides
    prs.part.drop_rel(sld.rId)
    prs.slides._sldIdLst.remove(sld)
TITLE, CONTENT, BLANK = prs.slide_layouts[0], prs.slide_layouts[1], prs.slide_layouts[6]


def pic(slide, name, x, y, w):
    slide.shapes.add_picture(str(PLOTS / name), Inches(x), Inches(y), width=Inches(w))


def runs(p, parts, size):
    """parts: str or list of (text, style) with style in {'', 'i', 'b', 'code'}; 'code' = orange Consolas like the file names."""
    for text, style in ([(parts, "")] if isinstance(parts, str) else parts):
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.italic = "i" in style.split() or None
        r.font.bold = "b" in style.split() or None
        if "code" in style.split():
            r.font.name = "Consolas"
            r.font.color.theme_color = MSO_THEME_COLOR.ACCENT_2


def bullets(slide, x, y, w, items, size=14, gap=True):
    """Text box with Arial '•' bullets and an empty bullet line between items, as in the original deck."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(1))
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
        if item is not None:
            runs(p, item, size)
        else:
            p.add_run().font.size = Pt(size)
    return tb


def table(slide, x, y, w, rows, size=11, col_w=None, header_rows=1, merges=()):
    """Black header row (bold white), grey/white banding, thin black grid, Carlito: the original deck's tables."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.25 * len(rows)))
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
        tbl.rows[i].height = Emu(int(Inches(0.2)))
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_top = cell.margin_bottom = Emu(9525)
            cell.margin_left = cell.margin_right = Emu(36000)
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
    for (r0, c0), (r1, c1) in merges:
        tbl.cell(r0, c0).merge(tbl.cell(r1, c1))
    return shape


def blank():
    return prs.slides.add_slide(BLANK)


# ---------------------------------------------------------------- 1. title
s = prs.slides.add_slide(TITLE)
s.shapes.title.text = "Small NN for d0 on the FPGA"
s.placeholders[1].text = "train it to measure d0, not guess 0 – flat-d0 training + hit features"

# ---------------------------------------------------------------- 2. data + definition
s = prs.slides.add_slide(CONTENT)
s.shapes.title.text = "Same plots as before, new model"
body = s.placeholders[1].text_frame
body.text = ""
lines = [[("Data: ", ""), (DATA, "code"), (" – single muons, truth outer-tracker hits", "")],
         "93,359 particles → 60,634 with ≥3 outer hits, |η| < 2.8, pT 1.9–199 GeV · 48,508 train / 12,126 test",
         [("Displaced copies: ", "b"), ("shift every track's hits sideways → true d0 flat in ±2 mm, same hit scatter (FastFit d0 moves by exactly the shift)", "")],
         [("Model: ", ""), ("FastFit + small NN", "i"), (", predicts value + σ, run in FPGA fixed point (18/18/20 bit)", "")]]
for i, l in enumerate(lines):
    p = body.paragraphs[0] if i == 0 else body.add_paragraph()
    runs(p, l, 16)
ph = s.placeholders[1]
ph.left, ph.top, ph.width, ph.height = Inches(0.84), Inches(1.55), Inches(11.7), Inches(2.3)
pic(s, "resolution_definition.png", 3.9, 3.95, 5.3)

# ---------------------------------------------------------------- 3. old net predicted 0
s = blank()
pic(s, "d0_old_vs_new_scatter.png", 0.15, 0.2, 7.9)
bullets(s, 8.3, 0.6, 4.7, [
    [("Old 8×8 (top): ", "b"), ("d0 ≈ 0 for everything – flat line on displaced tracks", "")],
    "Prompt muons: true d0 only ~9 µm wide, FastFit error ~50 µm → “say 0” wins the loss",
    [("New (bottom): ", "b"), ("train on d0 flat in ±2 mm → guessing doesn't pay, it has to measure", "")],
    "Slope 0.99 on displaced tracks",
    "Prompt zoom looks like a blob: errors (~12–100 µm) are bigger than the 9 µm true spread – that's the real resolution"], size=13)

# ---------------------------------------------------------------- 4. d0 measured on displaced tracks
D0 = "32×32 NN + hit features"
s = blank()
pic(s, "d0_disp_fastfit_measured.png", 0.0, 0.15, 6.67)
pic(s, "d0_disp_nn_measured.png", 6.67, 0.15, 6.67)
bullets(s, 0.32, 4.6, 6.0, [
    [("Displaced test tracks (flat ±2 mm). Left ", ""), ("FastFit", "i"), (", right ", ""), (D0, "i")],
    "NN better in every pT/η bin, most at high pT and in the endcap",
    "Core width: 51 → 28 µm all η, 16.3 → 12.1 µm barrel"], size=12)
counts = list(csv.reader((PLOTS / "bin_counts.csv").open()))[1:-1]  # last bin (2.6-2.8) is empty
tot = [sum(int(r[k]) for r in counts) for k in range(2, 8)]
table(s, 6.42, 4.5, 6.8, [["True |η| bin", "0–30 GeV", "30–65", "65–100", "100–135", "≥135", "All"]]
      + [[f"{float(r[0]):.1f}–{float(r[1]):.1f}", *r[2:]] for r in counts] + [["Total", *map(str, tot)]], size=7,
      col_w=[1.0, 0.95, 0.95, 0.95, 0.95, 0.95, 1.05])

# ---------------------------------------------------------------- 5. d0 measured on prompt tracks
s = blank()
pic(s, "d0_prompt_fastfit_measured.png", 0.0, 0.15, 6.67)
pic(s, "d0_prompt_nn_measured.png", 6.67, 0.15, 6.67)
bullets(s, 0.32, 4.6, 12.5, [
    "Same net on the normal (prompt) test tracks: same widths as displaced → it measures, doesn't care where d0 is",
    "Real resolution: ~6–10 µm at high pT barrel, ~100+ µm at pT < 30 GeV",
    "The old “flat 7–9 µm everywhere” was the 9 µm prior, not resolution"], size=13)

# ---------------------------------------------------------------- 6. d0 predicted sigma vs measured, displaced
s = blank()
pic(s, "d0_disp_nn_predicted.png", 0.0, 0.13, 6.56)
pic(s, "d0_disp_nn_measured.png", 6.67, 0.13, 6.56)
pic(s, "d0_disp_parity.png", 8.78, 4.54, 4.45)
c1, c2 = STATS["d0_disp_cov"]
bullets(s, 0.6, 4.75, 7.9, [
    f"Now a real test of σ: displaced tracks, {100 * c1:.0f}% inside ±1σ, {100 * c2:.0f}% inside ±2σ (ideal 68 / 95)",
    "Predicted σ follows the measured width bin by bin, 6 µm → 200 µm (right) – one low-pT endcap bin (|η| 2.2–2.4) over-predicts",
    "Old 512/512/256 NN: 12% inside ±1σ"], size=12)

# ---------------------------------------------------------------- 5. z0 measured: nothing changes
s = blank()
pic(s, "z0_fastfit_measured.png", 0.1, 0.07, 6.6)
pic(s, "z0_nn_measured.png", 6.7, 0.15, 6.6)
bullets(s, 0.32, 4.6, 6.1, [
    "z0 resolution: NN = FastFit, every bin",
    [("The old “z0 gain” was just a ", ""), ("constant +196 µm FastFit offset", "b"), (" – subtract it and you get the same as the NN", "")],
    "Same offset in all 4 samples we have (table) → probably a reference-point convention, not checked"], size=12)
table(s, 6.75, 4.75, 6.3, [["Sample", "Tracks", "FastFit z0 − truth (median)"],
                           ["10μ, full η (training)", "60,633", "195.7 µm"], ["10μ, |η| < 0.9 (old slides)", "22,511", "196.0 µm"],
                           ["6π, pT 0.5–50", "4,277", "196.8 ± 7 µm"], ["ttbar PU200", "37,032", "191.4 ± 10 µm"]], size=11,
      col_w=[2.6, 1.1, 2.6])

# ---------------------------------------------------------------- 5b. z0 offset: tracks per bin, per dataset
s = blank()
B = json.loads((PLOTS / "z0_offset_bins.json").read_text())
names = list(B)
cellfmt = lambda c: ("–" if c["median"] is None else f"{c['median']:.0f} ± {c['err']:.0f}" if c["err"] >= 1 else f"{c['median']:.0f}")


def bin_rows(kind, first):
    head = [[first] + [x for n in names for x in (n, "")], [""] + ["tracks", "offset [µm]"] * len(names)]
    body = [[k] + [x for n in names for x in (f"{B[n][kind][k]['n']:,}", cellfmt(B[n][kind][k]))] for k in B[names[0]][kind]]
    return head + body + [["All"] + [x for n in names for x in (f"{B[n]['all']['n']:,}", cellfmt(B[n]["all"]))]]


merge = [((0, 1 + 2 * j), (0, 2 + 2 * j)) for j in range(len(names))] + [((0, 0), (1, 0))]
widths = [1.15] + [1.0, 1.85] * len(names)
table(s, 0.44, 0.3, 12.5, bin_rows("eta", "True |η| bin"), size=10, col_w=widths, header_rows=2, merges=merge)
table(s, 0.44, 3.55, 12.5, bin_rows("pt", "True pT bin [GeV]"), size=10, col_w=widths, header_rows=2, merges=merge)
bullets(s, 0.6, 5.9, 12.2, [
    "offset = median(FastFit z0 − true z0) per bin, ± = rough stat. error on the median, – = fewer than 20 tracks",
    "Every bin with ≥20 tracks agrees with 196 µm within ~2× its error · ttbar |η| ≥ 2.8: FastFit z0 just breaks (outside acceptance) · the two 10μ samples share most tracks"],
        size=11, gap=False)

# ---------------------------------------------------------------- 6. z0 predicted sigma + offset
s = blank()
pic(s, "z0_nn_predicted.png", 0.0, 0.13, 6.56)
pic(s, "z0_offset.png", 6.67, 0.13, 6.56)
pic(s, "z0_parity.png", 8.78, 4.54, 4.45)
z1, z2 = STATS["z0_cov"]
bullets(s, 0.6, 4.75, 7.9, [
    f"Right: median error – FastFit − {STATS['z0_offset_um']:.0f} µm (green) lands exactly on the NN (pink)",
    f"But the z0 σ is useful: {100 * z1:.0f}% inside ±1σ (a bit cautious), tracks the real error per track",
    "→ z0: subtract a constant (register), keep the 8×8 only if we want the σ (~25 DSP)"], size=12)

# ---------------------------------------------------------------- 10. phi
P = STATS["phi_core_mrad_all_barrel"]
ph_ = lambda n, k: P[f"{n} | {k}"]
s = blank()
pic(s, "phi_disp_vs_prompt.png", 0.15, 0.2, 7.9)
ff, old, new = ph_("FastFit", "disp"), ph_("8×8 NN, 5 FastFit, trained prompt (old)", "disp"), \
    ph_("16×16 NN + hit features, trained flat ±2 mm", "disp")
bullets(s, 8.3, 0.6, 4.7, [
    [("Old φ gain (2–3×) was the same d0 ≈ 0 trick: ", "b"), ("d0 and φ errors are −0.9 correlated", "")],
    f"Old φ net on displaced tracks: {old[0]:.1f} mrad – 20× worse than FastFit ({ff[0]:.2f})",
    f"Trained flat ±2 mm: {new[0]:.2f} mrad all η, {new[1]:.3f} barrel (FastFit {ff[0]:.2f} / {ff[1]:.3f})",
    "→ real gain ~35% (endcap), ~15% barrel, same on prompt and displaced",
    "pT: NN only removes an η-dependent FastFit bias (0 → +3.8%) · η: nothing to gain"], size=13)

# ---------------------------------------------------------------- 11. hits: raw no, through FastFit algebra yes
Q = json.loads((HERE.parent / "summary" / "tables" / "size_quant.json").read_text())
q = lambda i, a, k="disp_core": next(r for r in Q["rows"] if (r["inputs"], r["arch"]) == (i, a))["prec"]["ref"][k][0]
s = blank()
pic(s, "hits_raw_circle_fit.png", 0.0, 0.15, 6.67)
bullets(s, 6.9, 0.4, 6.1, [
    [("Raw hits into an MLP: ", "b"), ("no size learns the circle fit (6k → 1.6M params)", "")],
    "d0 = µm effect in hits 20–110 cm out (1 part in 10⁶) – FastFit gets it with algebra, an MLP can't",
    [("Hits through FastFit-style algebra: ", "b"), ("yes", "")],
    "Hit features: 6 hit residuals to FastFit's circle, d0/c of 3 triplet sub-fits, # hits (13 numbers)",
    "Not costed on the FPGA yet (~6 sqrt + 3 small fits)"], size=13)
table(s, 6.9, 4.7, 6.0, [["32×32 d0 net, displaced test", "Core, all η", "Core, barrel"],
                         ["FastFit alone", f"{Q['fastfit']['disp_core']:.1f} µm", f"{Q['fastfit']['disp_core_barrel']:.1f} µm"],
                         ["NN on 5 FastFit numbers", f"{q('ff_only', '32x32'):.1f} µm", f"{q('ff_only', '32x32', 'disp_core_barrel'):.1f} µm"],
                         ["NN on FastFit + hit features", f"{q('ff_hitfeat', '32x32'):.1f} µm", f"{q('ff_hitfeat', '32x32', 'disp_core_barrel'):.1f} µm"]],
      size=12, col_w=[3.0, 1.5, 1.5])

# ---------------------------------------------------------------- 12. size + bits
s = blank()
pic(s, "size_scan.png", 0.0, 0.15, 6.67)
pic(s, "quant_scan.png", 6.67, 0.15, 6.67)
bullets(s, 0.32, 4.6, 12.5, [
    "Size: gains up to 32×32, flat to 64×64, bigger slightly worse (3 seeds each, 4×4 → 256×256 = 9 → 14k DSP)",
    "Bits: ≥16 bit = float, 14 bit +5–10%, ≤12 bit breaks (±2 mm range at ~1 µm steps needs ≥16 bits). Activations most sensitive",
    "Fewer bits don't save DSPs here: one DSP does 27×18 bit, LUT multipliers only below ~10 bit (rule of thumb, not checked)"], size=12, gap=False)

# ---------------------------------------------------------------- 12b. more track information
F = json.loads((HERE.parent / "summary" / "tables" / "features.json").read_text())
f_ = lambda i, a: next(r["mean"] for r in F["rows"] if (r["inputs"], r["arch"]) == (i, a))
s = blank()
pic(s, "features_scan.png", 0.0, 0.15, 6.67)
bullets(s, 6.9, 0.3, 6.2, [
    [("Kernel maps ", "b"), ("(|c|, c², cot θ, cosh η, c·cosh η, 7 bumps in |η|): no new info – a 32×32 builds them itself. ", ""),
     ("Helps small nets: ", ""), (f"8×8 on FastFit {f_('ff_only', '8x8')[0]:.1f} → {f_('ff_kernel', '8x8')[0]:.1f} µm", "")],
    "Fit quality, z residuals, leave-one-out d0, Taubin fit: ≤ 1 µm each, inside the seed spread",
    f"All together, 32×32: {f_('ff_hitfeat', '32x32')[0]:.1f} → {f_('hf_clean', '32x32')[0]:.1f} µm all η, barrel unchanged (~12 µm)",
    [("Hit radii looked like 28 → 10 µm: ", ""), ("a leak", "b"), (" – the synthetic shift moves hits off their layers, net reads the shift (predicts 0 on prompt). Needs a real displaced sample", "")]],
        size=12)
rows = [["d0 net", "Inputs", "DSP", "Core all η", "Barrel"]]
for name, i, a, d in (("8×8", "hf_kernel", "8x8", 67), ("8×8", "hf_clean", "8x8", 97), ("16×16", "ff_hitfeat", "16x16", 118),
                      ("32×32", "ff_hitfeat", "32x32", 339), ("32×32", "hf_clean", "32x32", 542)):
    m = f_(i, a)
    rows.append([name, {"hf_kernel": "+ kernel", "hf_clean": "+ all clean", "ff_hitfeat": "FastFit + hit feat."}[i], str(d), f"{m[0]:.1f} µm", f"{m[1]:.1f} µm"])
table(s, 0.5, 4.75, 6.0, rows, size=10, col_w=[0.8, 1.9, 0.7, 1.3, 1.3])

# ---------------------------------------------------------------- 13. what to build
s = blank()
table(s, 0.44, 0.48, 10.5, [["Param", "What to build", "DSP", "Why"],
                            ["d0", "32×32 NN on FastFit + hit features, trained flat ±2 mm", "339", "51 → 28 µm core (16 → 12 barrel), real σ"],
                            ["φ", "16×16 NN on FastFit + hit features, trained flat ±2 mm", "118", "0.30 → 0.19 mrad core"],
                            ["z0", "FastFit − 196 µm (register)", "0", "only an offset to fix"],
                            ["pT", "η-indexed bias table (not tested yet)", "0", "only a bias to fix"],
                            ["η", "FastFit as is", "0", "nothing to gain"],
                            ["Total", "+ hit features (not costed)", "~460", "≈ 4% of one VU13P, budget ~2k"]],
      size=14, col_w=[0.8, 5.0, 0.9, 3.8])
bullets(s, 0.6, 4.3, 11.5, [
    [("All on ", ""), (DATA, "code"), (", truth hits; displaced = synthetic shift (no extra material, no lost inner hits)", "")],
    "Cheaper: 8×8 on all clean features (97 DSP) ≈ 16×16 on FastFit + hit features (118 DSP), ~1 µm worse than 32×32",
    "Not done yet: hit-feature cost, hls4ml / Vivado (DSPs are estimates), ttbar PU200, real displaced sample"], size=14)

prs.save(OUT)
print(OUT, len(prs.slides), "slides")
