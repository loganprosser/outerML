"""Two slides for the end of 'reco final - fall26.pptx' (step 7, after 'Same stubs'): what an L1 stub carries and what each fit uses
from it (stubfig.py: stub_schematic.png + table), and what each addition of our fit buys on the same official stubs (table from
reco/kf-holistic/holistic_all.json, beam mode, all |eta|; W/T/L from kf-holistic/results.json and kf-pileup/results.json).
  python slides_stubs.py BASE OUT            BASE + the two slides at the end
  python slides_stubs.py BASE OUT --only-new only the two slides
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
PLOTS, RECO = HERE / "plots", HERE.parent / "reco"
assert Path(OUT).name not in subprocess.run(["lsof"], capture_output=True, text=True).stdout, "PowerPoint has the output open"
GREY = RGBColor.from_string("A6A6A6")
X0, W0 = 0.95, 11.45
TAG = "Step 7 · the L1 Kalman filters"
prs = Presentation(BASE)
N_OLD = len(prs.slides)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(HERE / "helpers.py").read())  # pic(), bullets(), text(), table(), notes()
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
ROWS = json.loads((RECO / "kf-holistic" / "holistic_all.json").read_text())["beam"]["rows"]
GH = json.loads((RECO / "kf-holistic" / "results.json").read_text())["grid_summary"]
GP = json.loads((RECO / "kf-pileup" / "results.json").read_text())["pu_mu"]["all"]["beam"]["grid_summary"]
FINAL = "P2 pre-kink 0.08 at 8cm + LUT"


def new(title, note):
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
    text(s, X0, 0.22, W0, 0.4, [(TAG, "")], 12, GREY, align=PP_ALIGN.RIGHT)
    return s


# ---------------------------------------------------------------- what a stub carries
s = new("What a stub carries, and what each fit uses", notes(
    "Left: an L1 stub. Each module has two sensors a few mm apart; the stub is the lower sensor's cluster plus the bend, the offset of "
    "the upper cluster from where a straight track from the beam line would cross (larger for lower pT). Right: in the 3.8 T field "
    "the charge drifts sideways, so the cluster sits off the true crossing (Lorentz shift). Table: what the default L1 Kalman filter "
    "and our fit take from each stub. Not to scale.",
    "Lorentz shift per module, from the gun17 stubs and their matched offline hits: barrel 2S 38.7 µm, barrel PS 11.8-38.7 µm (tilt "
    "dependent), disks < 1 µm. Bend: the official 3-bit (PS) / 4-bit (2S) code; its error is the upper cluster's pitch/√12 plus the "
    "code's rounding. Default filter: stub errors pitch/√12 and length/√12 in separate φ and z terms, scattering as an extra φ error "
    "0.75 mrad × (1 GeV / pT) per stub, bend used by the tracklet track finder only (reco/kf-compare/report.md section A). Ours: "
    "reco/kf-holistic/report.md section 1."))
with Image.open(PLOTS / "stub_schematic.png") as im:
    fh = 10.4 * im.height / im.width
pic(s, "stub_schematic.png", X0 + (W0 - 10.4) / 2, 1.6, 10.4)
rows = [["From each stub", "Default L1 Kalman filter", "Our fit"],
        ["Position", "Error from strip pitch and length, φ and z apart", "The module’s exact error shape"],
        ["Lorentz shift", "Not corrected", "Subtracted: one number per module"],
        ["Bend", "Only to find the track", "A second measurement per stub"],
        ["Scattering", "An extra φ error per stub", "Kinks between layers"]]
table(s, X0, 1.6 + fh + 0.1, W0, rows, size=14, col_w=[2.2, 4.75, 4.5])

# ---------------------------------------------------------------- what each addition buys
COLS = [("pt", "2-5"), ("pt", ">=135"), ("phi", "2-5"), ("phi", ">=135"), ("z0", "2-5"), ("z0", ">=135")]
STEPS = [("Default L1 Kalman filter", "official KF"), ("Our fit, raw stubs", "0 W raw stubs"), ("+ Lorentz shift", "1 W +Lorentz"),
         ("+ bend", "2 W +Lorentz +bend"), ("+ scattering kinks", "3 G (+scattering)"),
         ("+ material before the first layer", "P2 pre-kink 0.08 at 8cm"), ("+ bias table (final)", FINAL)]
val = lambda row, p, b: ROWS[row][f"{p}|all|{b}"]
fmt = dict(pt="{:.2f}", phi="{:.3f}", z0="{:.2f}")
rows = [["1σ, all |η|", "pT [%]\n2–5 GeV", "pT [%]\n≥135 GeV", "φ [mrad]\n2–5 GeV", "φ [mrad]\n≥135 GeV", "z0 [mm]\n2–5 GeV", "z0 [mm]\n≥135 GeV"]]
rows += [[name] + [fmt[p].format(val(row, p, b)) for p, b in COLS] for name, row in STEPS]
fh_, ff_ = GH["all|beam|final+LUT|official KF"], GH["all|beam|final+LUT|firmware KF (bit-accurate; muons also with a firmware track)"]
ph_, pf_ = GP["final + LUT vs official KF"], GP["final + LUT vs firmware KF"]
s = new("Same stubs: no bin worse than either filter", notes(
    "1σ resolution of the default L1 Kalman filter and of our fit with each addition in turn, on the same official stubs of the same "
    "~40,000 muons (gun17, no pileup), beam mode (4 parameters, d0 = 0 ± 10 µm), all |η|, at the lowest and highest pT bins. Best "
    "value per column in bold.",
    "Bias table: median error per (charge, |η|, curvature), built on one half of the events and applied to the other; without it pT "
    "is worse than the default filter below 10 GeV (a curvature scale error that grows with |η|). Counts: cells of 7 pT bins × 4 |η| "
    "regions × 4 parameters; 'equal' = the 95% bootstrap interval of the difference contains 0. Free mode (+ d0): "
    f"{GH['all|free|final+LUT|official KF']['W']} better, {GH['all|free|final+LUT|official KF']['T']} equal, "
    f"{GH['all|free|final+LUT|official KF']['L']} worse. Pileup: CMSSW_17_0_0 muon gun at 200 pileup (tracker-only mixing, local "
    "minimum-bias library), same pipeline. reco/kf-holistic/report.md, reco/kf-pileup/report.md."))
tb = table(s, X0, 1.4, W0, rows, size=14, col_w=[3.55, 1.3, 1.3, 1.35, 1.35, 1.3, 1.3]).table
for j, (p, b) in enumerate(COLS, 1):  # best per column in bold
    i = 1 + min(range(len(STEPS)), key=lambda k: val(STEPS[k][1], p, b))
    tb.cell(i, j).text_frame.paragraphs[0].runs[0].font.bold = True
bullets(s, X0, 1.4 + 0.3 * len(rows) + 0.75, W0, [
    f"Against the default filter: {fh_['W']} bins better, {fh_['T']} equal, {fh_['L']} worse; against the firmware filter: "
    f"{ff_['W']} better.",
    f"At 200 pileup (new muon samples): {ph_['W']} better, {ph_['T']} equal, {ph_['L']} worse; firmware: {pf_['W']} better."],
    size=17, h=1.0)

if ONLY_NEW:
    for sld in list(prs.slides._sldIdLst)[:N_OLD]:
        prs.part.drop_rel(sld.rId)
        prs.slides._sldIdLst.remove(sld)
prs.save(OUT)
print("saved", len(prs.slides), "slides to", OUT)
