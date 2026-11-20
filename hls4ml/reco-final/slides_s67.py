"""Two slides for steps 6 and 7 of 'reco final - fall26.pptx': why overlapping strips as boxes gain little (table + boxwidths.py:
box_widths.png; goes after 'Small additions on top of the fit'), and where the two Kalman filters come from (table; goes before
'Same stubs: our fit against both L1 Kalman filters'). Built on the deck's own template (BASE, read only).
  python slides_s67.py BASE OUT            BASE + the two slides at the end
  python slides_s67.py BASE OUT --only-new only the two slides, to paste into the open deck
"""
import copy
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
assert Path(OUT).name not in subprocess.run(["lsof"], capture_output=True, text=True).stdout, "PowerPoint has the output open"
HEX = lambda h: RGBColor.from_string(h.lstrip("#"))
BLUE, PINK, GREY, DARK = HEX("#0072B2"), HEX("#CC79A7"), HEX("#A6A6A6"), HEX("#404040")
X0, W0 = 0.95, 11.45
prs = Presentation(BASE)
N_OLD = len(prs.slides)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(HERE / "helpers.py").read())  # figure(), pic(), bullets(), text(), table(), notes()
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
S6, S7 = "Step 6 · small additions on top of the fit", "Step 7 · the L1 Kalman filters"
# reco/reco-edges/report.md section C (W, prompt, 12,126 test tracks): variants 1 (kept hits), 2 (+ overlap hits), 3a (+ boxes);
# columns z0 all [mm], z0 on the 1,140 barrel tracks with an overlap along the strip [mm], d0 all [µm], eta all [1e-4]
EDGE = {"weighted fit": (1.647, 0.994, 146.69, 21.83), "+ overlap hits as extra points": (1.483, 0.888, 139.02, 20.01),
        "+ overlap strips as boxes": (1.468, 0.823, 138.67, 19.69)}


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


# ---------------------------------------------------------------- step 6: overlapping strips as boxes
z0_gain = 100 * (1 - EDGE["+ overlap strips as boxes"][0] / EDGE["+ overlap hits as extra points"][0])
s = new(f"Overlapping strips as boxes: valid, but z0 gains only {z0_gain:.0f}%", notes(
    "Where two neighbouring modules overlap, a track can leave a hit in both. The two strips must both contain the crossing, so it "
    "lies in their intersection (the box). Table: 1σ resolution of the weighted fit (prompt, 12,126 test tracks), with the overlap "
    "hits added as ordinary points, and with each pair that overlaps along the strip replaced by its box (centre of the box, error "
    "= box length/√12). Figure: the error along the strip that the fit is given in each case, and a PS macro-pixel for scale.",
    "Validity (simulation truth): the crossing lies inside the box for 98.2% (barrel 2S) to 99.2% (endcap 2S) of pairs; box length "
    "0.56 cm median in the barrel (1.39 cm endcap) instead of 5.03 cm; box centre error 2.4 mm rms against 22.5 mm for one strip. "
    "η (all tracks): " + ", ".join(f"{v[3]}" for v in EDGE.values()) + " ×10⁻⁴. The barrel subset is 1,140 tracks with a "
    "neighbour along the strip (9% of the test set); boxes help there by 7% in z0 and η, mostly from 2S. Boxes for PS pairs give "
    "nothing (the box is still 0.7 of a 1.47 mm macro-pixel) and cost a little d0; widening the box by 0.5 mm for safety loses the "
    "whole gain. For two strips of equal length the inverse-variance mean of the two hits and the box centre are the same point, "
    "so the box only changes the weight. 'The neighbour did not fire': module edges estimated from the hit positions (40 ttbar "
    "events) fail the truth check (7% of excluded crossings inside the excluded strip for barrel 2S, 31% endcap 2S, 82-92% PS), "
    "so no refit was done; it needs the CMSSW module geometry. FPGA: the intersection itself is a few adds and compares; the cost "
    "is passing the second stub of the layer, which an L1 track candidate does not carry. reco/reco-edges/report.md, "
    "reco/reco-overlap/report.md."), S6)
rows = [["On the weighted fit", "z0 [mm],\nall tracks", "z0 [mm], barrel tracks with\nan overlap along the strip (9%)", "d0 [µm],\nall tracks"]]
rows += [[k, f"{v[0]:.3f}", f"{v[1]:.3f}", f"{v[2]:.1f}"] for k, v in EDGE.items()]
table(s, X0, 1.5, W0, rows, size=15, col_w=[4.0, 2.1, 3.35, 2.0])
with Image.open(PLOTS / "box_widths.png") as im:
    fh = 9.6 * im.height / im.width
pic(s, "box_widths.png", X0 + (W0 - 9.6) / 2, 3.12, 9.6)
bullets(s, X0, 3.12 + fh + 0.08, W0, [
    "The box is valid (the crossing lies inside it for 98–99% of 2S pairs), but its centre is the mean of the two strips, which the "
    "fit already uses: only the weight changes.",
    "Even as a box, a 2S overlap is four times coarser than one PS hit, and the PS hits set z0. PS overlaps shrink only to 0.7 of a "
    "1.47 mm macro-pixel.",
    "“The neighbour did not fire” is not usable: module edges estimated from the hits fail the truth check. On the FPGA each box "
    "also needs the layer’s second stub, which an L1 track does not carry."], size=16, h=1.6)

# ---------------------------------------------------------------- step 7: where the two Kalman filters come from
s = new("Where the two Kalman filters come from", notes(
    "The two official CMS L1 track fits that the next slide compares with our fit, and how each differs from it.",
    "Default: Configuration/StandardSequences/python/L1TrackTrigger_cff.py runs L1THybridTracks (TrackFindingTracklet/python/"
    "l1tTTTracksFromTrackletEmulation_cfi.py; 4 parameters, extended clone with 5); the fit is HybridFit, which calls the TMTT "
    "floating-point Kalman filter (TrackFindingTMTT/src/KFbase.cc, KFParamsComb.cc) with default settings. Stub error pitch/√12 and "
    "length/√12 (fixed 100 µm / 1.467 mm PS, 90 µm / 5.025 cm 2S); scattering term 0.00075/pT added to the φ error of each stub "
    "independently, with the seed pT; the process noise between layers is zero (KFbase.cc, 'currently zero'). Up to 4 stubs per "
    "layer and 2 skipped layers tried; keeps the state with the most stubs that pass χ², z0 and pT cuts. Firmware: the HYBRID_NEWKF "
    "chain of TrackFindingTracklet/test/L1TrackNtupleMaker_cfg.py (tracklet, then TM, DR, KF, TQ, TFP), trklet::KalmanFilter with "
    "integer emulation; stub variance (2·dφ)² and (2·dz)² from the stub's half-widths (State.cc), no scattering term, 4 parameters "
    "only (TrackTrigger/python/Setup_cfi.py:177). Efficiency: firmware 0.990, default 0.987. Sample gun17: 2 × 2000 events with muon "
    "pairs, flat pT 2-30 and 30-200 GeV, D121 geometry, no pileup. reco/kf-compare/report.md, reco/kf-firmware/report.md."), S7)
text(s, X0, 1.45, W0, 1.0, "Both are CMS’s own L1 track fit (CMSSW_17_0_0, L1Trigger/TrackFindingTracklet), run on the same "
     "40,000 simulated muons (geometry D121, no pileup). Both fit the stubs that the tracklet track finder groups into a track: "
     "it pairs stubs in neighbouring layers into seeds and adds matching stubs from the other layers.", 17)
rows = [["", "Default L1 Kalman filter", "Firmware Kalman filter", "Our fit"],
        ["What it is", "Floating-point Kalman filter from the TMTT (time-multiplexed track trigger) design; makes CMS’s standard "
         "L1 tracks", "Bit-accurate emulation of the FPGA firmware’s Kalman filter (integer arithmetic)",
         "Error-weighted fit, with and without scattering kinks"],
        ["Stubs used", "Keeps the most stubs that pass χ² cuts: 5.74 per track", "Keeps fewer: 5.13 per track",
         "The default filter’s stubs"],
        ["Error per stub", "Strip pitch/√12 across, length/√12 along, per module type", "Full stub width squared, per module",
         "The offline hit’s 3×3 error matrix"],
        ["Multiple scattering", "Extra φ error of 0.75 mrad × (1 GeV / pT) per stub; no kinks between layers", "None",
         "Kinks between layers, in φ and z"],
        ["Parameters", "4 (d0 = 0); a 5-parameter version for d0", "4 only, no d0", "4 with the beam line, or 5"]]
table(s, X0, 2.62, W0, rows, size=14, col_w=[1.75, 3.65, 3.1, 2.95])
bullets(s, X0, 5.9, W0, ["The firmware filter is the weaker one: fewer stubs, a coarser error per stub and no scattering term. "
                          "Not from integer rounding: the same algorithm in double precision gives the same result."], size=16, h=0.8)

if ONLY_NEW:  # keep only the two new slides (added first, so their part names do not clash)
    for sld in list(prs.slides._sldIdLst)[:N_OLD]:
        prs.part.drop_rel(sld.rId)
        prs.slides._sldIdLst.remove(sld)
prs.save(OUT)
print("saved", len(prs.slides), "slides to", OUT, "| box z0 gain", round(z0_gain, 2), "%")
