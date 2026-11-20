"""Four slides for 'reco final - fall26.pptx', step 8: what the Cramer-Rao limit is (crformula.py: f_crlb.png; goes before 'Bigger
nets'), the best model against pT (bestpt.py: best_pt.png), its error distributions (best_dist.png) and where the tails come from
(tailsfig.py: tails.png, reco/reco-tails). Numbers from plots/best_pt.json
and reco/reco-hitmodel/crlb_summary.json. Built on the deck's own template (BASE, read only).
  python slides_best.py BASE OUT            BASE + the four slides at the end
  python slides_best.py BASE OUT --only-new only the four slides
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
assert Path(OUT).name not in subprocess.run(["lsof"], capture_output=True, text=True).stdout, "PowerPoint has the output open"
GREY = RGBColor.from_string("A6A6A6")
X0, W0 = 0.95, 11.45
prs = Presentation(BASE)
N_OLD = len(prs.slides)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(HERE / "helpers.py").read())  # figure(), notes(), text()
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
B = json.loads((PLOTS / "best_pt.json").read_text())
T5 = ("d0", "z0", "phi", "pt", "eta")
SYM = dict(d0="d0", z0="z0", phi="φ", pt="pT", eta="η")
TAG = "Step 8 · the best model"
lo = {t: B[t]["ratio"][0] for t in T5}  # pT 0-30 GeV
hi = {t: B[t]["ratio"][1:] for t in T5}  # pT >= 30 GeV
pc = lambda r: 100 * (r - 1)


def new(title, note, tag=TAG):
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


CR = json.loads((HERE.parent / "reco" / "reco-hitmodel" / "crlb_summary.json").read_text())["cls+fpga"]["ms"]
s = new("The limit: the best any fit can do with these hits", notes(
    "The Cramér-Rao bound: for any unbiased estimate of a track parameter from these hits, the variance is at least the diagonal "
    "element of the inverse Fisher information. Here the information is JᵀV⁻¹J: J how each hit position moves with each track "
    "parameter, V the covariance of the hit positions.",
    "Computed per track at its true trajectory (the sim-hit positions), with the best fit's hits (both sensors, first cluster of each "
    "sim hit). V: hit errors per cluster-width class (measured) + multiple scattering as two Highland kinks after every hit, which "
    "correlates the hits. The 1σ of a group of tracks: (P84.13 − P15.87)/2 of Gaussian draws with each track's limit σ. All tracks: "
    + ", ".join(f"{t} {CR[t]['all']:.4g}" for t in T5) + " (d0, z0 µm; φ mrad; pT %; η 10⁻⁴). reco/reco-hitmodel/crlb.py, "
    "crlb_summary.json."), "Step 8 · bigger nets and the limit")
with Image.open(PLOTS / "f_crlb.png") as im:
    fh = 10.5 * im.height / im.width
pic(s, "f_crlb.png", X0 + (W0 - 10.5) / 2, 1.75, 10.5)
bullets(s, X0, 1.75 + fh + 0.45, W0, [
    "θ: the 5 track parameters.  J: how each hit moves when a parameter moves.  V: the hit errors (by cluster width) + multiple "
    "scattering.",
    "Computed per track at its true trajectory: no unbiased fit of these hits can do better.",
    "It assumes Gaussian errors, in the hits and in the scattering angles."], size=18, h=1.6)

over = [t for t in T5 if t != "d0"]
s = new(f"Best model vs pT: within {pc(max(max(hi[t]) for t in T5)):.0f}% of the limit above 30 GeV", notes(
    "Top: 1σ resolution per true-pT group of the weighted fit + its net (step 5), the best fit alone (with its lookup table), the best "
    "fit + a 16×16 net (best model) and the Cramér-Rao limit with the best fit's hits. Shaded: ±1 bootstrap sd of the best model.",
    "Best model: one 16×16 net per parameter on the best fit's outputs, fixed point, mean prediction of 3 trained copies (the step-8 "
    "table quotes the mean of the copies' 1σ, about 1% higher). 12,126 muon test tracks, z0 prompt, the rest displaced. Limit: 1σ of "
    "Gaussian draws with each track's limit σ (class errors + scattering). Best model (limit) per group, 0-30, 30-65, 65-100, "
    "100-135, ≥135 GeV: " + "; ".join(f"{SYM[t]} " + ", ".join(f"{b:.3g} ({l:.3g})" for b, l in zip(B[t]["best"], B[t]["limit"]))
    for t in T5) + ". Slightly under the limit (d0, pT) is possible: the limit assumes Gaussian hit errors and an unbiased estimate, "
    "and the lookup table and nets correct biases. reco/reco-nn/test_errors.npz, reco/reco-hitmodel/crlb_summary.json, bestpt.py."))
figure(s, "best_pt.png", f"Below 30 GeV: {', '.join(SYM[t] for t in over)} {pc(min(lo[t] for t in over)):.0f}–"
       f"{pc(max(lo[t] for t in over)):.0f}% above the limit; d0 at it.", w=11.45, y=1.45, size=17)

b4 = lambda g: [100 * B[t]["beyond4_own"][g] for t in T5]
far = [v for g in ("0-30", "65-100", "135-inf") for v in b4(g)]
s = new(f"The errors follow the limit, except {min(far):.1f}–{max(far):.1f}% of tracks", notes(
    "Error (estimate − truth) of the best model in three true-pT groups, against the limit's prediction: the mean of each track's "
    "own Gaussian with its own limit σ. In each panel: the measured 1σ, the limit's 1σ for the same tracks, and the share of tracks "
    "further than 4× their own limit (a Gaussian: 0.006%).",
    "Tracks with |η| < 2.4 (beyond, the per-track limit is not reliable: 358 tracks, the z0 limit drops to about 12 µm). Beyond 4× "
    "own limit, per parameter (" + ", ".join(SYM[t] for t in T5) + "): 0-30 GeV " + ", ".join(f"{v:.1f}%" for v in b4("0-30"))
    + "; 65-100 GeV " + ", ".join(f"{v:.1f}%" for v in b4("65-100")) + "; ≥135 GeV " + ", ".join(f"{v:.1f}%" for v in b4("135-inf"))
    + ". The broad shape below 30 GeV is the mix of barrel and endcap tracks, whose limits differ, and the limit predicts it. "
    "bestpt.py, reco/reco-tails/report.md."))
figure(s, "best_dist.png", "Dashed: the limit’s prediction, each track’s own Gaussian. A Gaussian has 0.006% beyond 4×.",
       w=11.0, y=1.45, size=17)

TL = json.loads((PLOTS / "tails.json").read_text())
rep, bad = [100 * v for v in TL["reproduced_lowpt"].values()], list(TL["badhit_tail_highpt"].values())
s = new("The tails: real scattering at low pT, a bad hit at high pT", notes(
    "Left: scattering angle of the test muons at each layer, from their simulated (true) hits, in units of the Highland width θ0 "
    "that the limit uses, against a Gaussian. Right: share of tracks further than 4× their own limit, per true-pT group, for the best "
    "model (solid) and for the same fit run on the true hits with Gaussian hit errors added (dashed: real scattering, ideal readout).",
    f"Angles beyond 3 θ0: {TL['beyond3']:.1f}% (Gaussian 0.27%); beyond 5 θ0: {TL['beyond5']:.2f}% (Gaussian 6×10⁻⁵ %). Below 30 GeV "
    "the real-scattering fit reproduces " + ", ".join(f"{SYM[t]} {100 * v:.0f}%" for t, v in TL["reproduced_lowpt"].items())
    + " of the tail. At ≥135 GeV, tail tracks with a kept hit more than 4σ off: " + ", ".join(f"{SYM[t]} {v:.0f}%" for t, v in
    TL["badhit_tail_highpt"].items()) + f" (other tracks about 2%). Dropping the worst hit turns some scattering kinks into z0 and η "
    "tails; the lookup table and nets do not create tails. Tail errors below 30 GeV: z0 median "
    f"{TL['z0_tail_mm']:.1f} mm against {TL['z0_core_mm']:.2f} mm for the other tracks. Cells hold 19 to 42 tail tracks (20-30% "
    "statistical error). Not tested: energy loss along the track, delta rays separately. reco/reco-tails/report.md, tailsfig.py."))
with Image.open(PLOTS / "tails.png") as im:
    fh = 10.8 * im.height / im.width
pic(s, "tails.png", X0 + (W0 - 10.8) / 2, 1.4, 10.8)
bullets(s, X0, 1.4 + fh + 0.12, W0, [
    f"Below 30 GeV: scattering angles beyond 5 θ0 occur {TL['beyond5']:.1f}% of the time (a Gaussian: 6×10⁻⁵ %). Real scattering "
    f"with ideal hits gives {min(rep):.0f}–{max(rep):.0f}% of the tail.",
    f"At ≥135 GeV: a bad hit kept in the fit, in {min(bad):.0f}–{max(bad):.0f}% of tail tracks against about 2% of the others.",
    f"About 1% of tracks are off by ~10× the core (z0 below 30 GeV: {TL['z0_tail_mm']:.0f} mm against {TL['z0_core_mm']:.1f} mm). "
    f"χ²/ndf > 2 flags {TL['chi2_2']['flagged_all_pct']:.0f}% of tracks and catches {TL['chi2_2']['caught_pct']:.0f}% of these."],
    size=15, h=1.4)

if ONLY_NEW:
    for sld in list(prs.slides._sldIdLst)[:N_OLD]:
        prs.part.drop_rel(sld.rId)
        prs.slides._sldIdLst.remove(sld)
prs.save(OUT)
print("saved", len(prs.slides), "slides to", OUT)
