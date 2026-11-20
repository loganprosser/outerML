"""Step 3 of 'reco final - fall26.pptx': the reco hits and their errors. Appends 4 slides after the user's last slide (id 274), with
the figures of reco-final/sensors.py. Edits the deck in place (the user edits it in PowerPoint; never rebuild it from build_deck.py)."""
import copy
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from PIL import Image

HERE = Path("/Users/logan/Documents/dev/classe/trackDL/outerML/hls4ml/reco-final")
PLOTS = HERE / "plots"
D = HERE / "reco final - fall26.pptx"
HEX = lambda h: RGBColor.from_string(h.lstrip("#"))
BLUE, PINK, GREY, DARK = HEX("#0072B2"), HEX("#CC79A7"), HEX("#A6A6A6"), HEX("#404040")
X0, W0 = 0.95, 11.45
prs = Presentation(D)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(sys.path[0] + "/helpers.py").read())  # slide(), figure(), pic(), bullets(), text(), notes()
TITLES = [s.shapes.title.text for s in prs.slides if s.shapes.title is not None]
assert "Two hit types: PS and 2S modules" not in TITLES, "step 3 already added"
assert [s.slide_id for s in prs.slides][-1] == 274, "the deck changed: check where step 3 goes"
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
N = json.loads((PLOTS / "sensors.json").read_text())
STEP3 = "Step 3 · the reco hits and their errors"


def new(title, note):
    """slide() with a notes page: this deck's notes master has no placeholders, so copy slide 270's"""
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
    text(s, X0, 0.22, W0, 0.4, [(STEP3, "")], 12, GREY, align=PP_ALIGN.RIGHT)
    return s


a = N["all"]
s = new("Two hit types: PS and 2S modules", notes(
    f"Every reco hit of the {N['tracks']:,} muon-gun tracks with at least 3 reco hits (lower sensor, one hit per radius band), r against "
    "|z|, coloured by module type; 40,000 hits of each type drawn. The type comes from each hit's own error matrix: a long axis of "
    "0.42 mm is a PS macro-pixel, 14.5 mm a 2S strip; no other value occurs. Dashed lines: |η| = 0.9, 1.6, 2.4. The barrel reaches "
    "|z| = 120 cm; the inner barrel layers are flat near z = 0 and tilted further out.",
    f"PS {a['ps']:,} hits ({a['ps_barrel']:,} barrel, {a['ps_disk']:,} disks); 2S {a['2s']:,} ({a['2s_barrel']:,} barrel, "
    f"{a['2s_disk']:,} disks). Test tracks ({N['test_tracks']:,}): {N['test']['ps']:,} PS and {N['test']['2s']:,} 2S hits. "
    "Figure: reco-final/sensors.py, plots/sensors_map.png."))
figure(s, "sensors_map.png", f"PS: the 3 inner barrel layers and the inner disk rings, {a['ps']:,} hits. 2S: the 3 outer layers and "
       f"the outer rings, {a['2s']:,} hits.", w=10.0, y=1.5, size=17)

s = new("Hits per track: 3 PS and 3 2S in the barrel", notes(
    "Left: reco hits per radius band, by module type, barrel (solid) and disks (hatched). Right: mean reco hits per track against the "
    "true |η|, at most 6 (one per radius band). Same sample as the previous slide.",
    "Below |η| = 0.7 every track has 3 PS + 3 2S hits. Going forward the 2S hits fall off (about 2 per track at |η| 1.5, 0.7 at 2.1); "
    "above |η| ≈ 2.2 the remaining tracks have only PS hits. Figure: plots/sensors_counts.png."))
figure(s, "sensors_counts.png", "Barrel tracks carry 3 PS and 3 2S hits; going forward the 2S hits drop out, and above |η| ≈ 2.2 "
       "only PS hits remain.", w=10.0, y=1.5, size=17)

s = new("Each reco hit: the cell centre, with σ = width/√12", notes(
    "The cell behind each hit type, shaded where the particle may have crossed: the readout is binary, so every point of the cell is "
    "equally likely and the reco hit is the cell centre. Bottom: that flat density across a cell of width w, with ±1σ = ±w/√12.",
    "PS macro-pixel 100 µm × 1.47 mm (drawn to scale): σ 28.9 µm across, 0.42 mm along. 2S strip 90 µm × 5.03 cm (length not to "
    "scale): σ 26.0 µm across, 1.45 cm along. Through the sensor the error is 0: the hit lies on the sensor plane. These are CMSSW's "
    "stated errors, stored with each hit (ph2_xx … ph2_zx). Measured in simulation, two-strip clusters are better than stated "
    "(2S 17.2 µm, PS 11.6 µm; one-strip 21.9 and 27.3 µm). Figure: plots/sensors_cells.png."))
figure(s, "sensors_cells.png", "Binary readout: the particle crossed somewhere in the cell, every point equally likely. PS: 28.9 µm "
       "across, 0.42 mm along; 2S: 26.0 µm across, 1.45 cm along.", w=9.0, y=1.45, size=17)

s = new("Barrel hits: coarse along z, precise in x-y", notes(
    "One 73 GeV barrel muon (η = −0.03), all six hits on flat barrel modules. Each reco hit's offset from its simulated hit with ±1σ "
    "from its own error matrix, both views on the same scale. Left, side view: the sideways direction is z. Right, down the beam: "
    "across the strip in x-y; the inset zooms on the r = 84 cm hit (±80 µm window).",
    "Along z: ±1.45 cm (2S), ±0.42 mm (PS); the 2S hits sit 0.9 to 1.9 cm off the true path. Across the strip in x-y: ±26 µm (2S), "
    "±29 µm (PS). Along r: 0 (the sensor plane). On the disks the roles swap: z is exact and the radius is coarse. "
    "Figures: plots/plane_rz.png, plane_xy.png."))
w, gap, y = 5.5, 0.3, 1.45
x = X0 + (W0 - 2 * w - gap) / 2
pic(s, "plane_rz.png", x, y, w)
pic(s, "plane_xy.png", x + w + gap, y, w)
with Image.open(PLOTS / "plane_rz.png") as im:
    h = w * im.height / im.width
bullets(s, X0, y + h + 0.06, W0, ["Same muon, same scale: ±1.45 cm (2S) and ±0.42 mm (PS) along z, ±26 to 29 µm in x-y, zero along r."], size=17, h=0.7)
prs.save(D)
print("saved", len(prs.slides), "slides")
