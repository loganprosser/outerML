"""Step 4 of 'reco final - fall26.pptx': the error-weighted fit against the nets retrained on reco hits and FastFit, the same reco
hits and test tracks. Appends 6 slides after the user's slide 'So now using' (id 281): bars, then 1 sigma vs |eta| and pT per
parameter (make_plots.py: bars_weighted.png, ov3_*.png). Reads BASE, writes OUT (never the deck PowerPoint has open)."""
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

BASE, OUT = sys.argv[1:3]
HERE = Path("/Users/logan/Documents/dev/classe/trackDL/outerML/hls4ml/reco-final")
PLOTS = HERE / "plots"
HEX = lambda h: RGBColor.from_string(h.lstrip("#"))
BLUE, PINK, GREY, DARK = HEX("#0072B2"), HEX("#CC79A7"), HEX("#A6A6A6"), HEX("#404040")
X0, W0 = 0.95, 11.45
prs = Presentation(BASE)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(Path(sys.argv[0]).resolve().parent.joinpath("helpers.py")).read())  # figure(), pic(), bullets(), text(), notes()
assert [s.slide_id for s in prs.slides][-1] == 281, "the deck changed: check where step 4 goes"
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
N = json.loads((PLOTS / "numbers.json").read_text())
T, OV = N["table"], N["overlay"]
SC = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)
STEP4 = "Step 4 · the error-weighted fit"
W_DEF = ("Error-weighted fit: the helix that minimises Σ rᵀ C⁻¹ r, each reco hit's residual weighted by its own CMSSW error "
         "matrix (5 helix parameters + one arc length per hit, converged; 2 Gauss-Newton steps from FastFit land within 0.2%). "
         "No training, no multiple scattering; the same lower-sensor hits as FastFit and the nets. ")


def new(title, note):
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
    text(s, X0, 0.22, W0, 0.4, [(STEP4, "")], 12, GREY, align=PP_ALIGN.RIGHT)
    return s


v = lambda m, t, g="all": SC[t] * T[m][t][g]
row = lambda t, f: ", ".join(f"{n} {f(v(m, t))} ({f(v(m, t, 'barrel'))})" for n, m in
                             (("FastFit", "ff_reco"), ("nets", "reco_reco"), ("weighted fit", "w_reco")))
s = new("Weighted fit: ×0.5 to ×0.7 the retrained nets", notes(
    "1σ resolution of FastFit, the nets retrained on reco hits, and the error-weighted fit, all on the same reco hits of the same "
    "12,126 muon test tracks; all tracks and barrel (|η| < 0.9). Above each panel: weighted fit ÷ nets, all tracks. " + W_DEF,
    f"All (barrel): d0 [µm] {row('d0', lambda x: f'{x:.3g}')}; z0 [mm] {row('z0', lambda x: f'{x:.3g}')}; φ [mrad] "
    f"{row('phi', lambda x: f'{x:.3g}')}; pT [% of true pT] {row('pt', lambda x: f'{x:.3g}')}; η [10⁻⁴] {row('eta', lambda x: f'{x:.3g}')}. "
    "d0, φ, pT, η on the displaced (flat ±2 mm) copies, z0 on the prompt tracks."))
figure(s, "bars_weighted.png", "Same hits, no training: ×0.5 to ×0.7 the retrained nets over all tracks. In the barrel z0 and η "
       "drop to ×0.6 and ×0.5; d0, φ and pT gain 3 to 8%.", w=11.45, y=1.55, size=17)


def beats(t):
    e = {m: dict(map(tuple, OV[t][m]["eta"])) for m in ("ff_reco", "reco_reco", "w_reco")}
    return sum(e["w_reco"][b] < e["reco_reco"][b] for b in e["w_reco"]), len(e["w_reco"])


TAKE = dict(
    d0=lambda: (f"Below the nets in {beats('d0')[0]} of {beats('d0')[1]} |η| bins and all 5 pT groups. Barrel {v('w_reco', 'd0', 'barrel'):.1f} µm "
                f"(nets {v('reco_reco', 'd0', 'barrel'):.1f}, FastFit {v('ff_reco', 'd0', 'barrel'):.1f}); |η| ≥ 0.9: "
                f"{v('w_reco', 'd0', 'endcap'):.0f} µm against {v('reco_reco', 'd0', 'endcap'):.0f} µm."),
    z0=lambda: (f"Below the nets in every |η| bin and pT group. Barrel {v('w_reco', 'z0', 'barrel'):.2f} mm (nets "
                f"{v('reco_reco', 'z0', 'barrel'):.2f}, FastFit {v('ff_reco', 'z0', 'barrel'):.2f}). Above |η| ≈ 2.2 only PS hits remain, "
                "and FastFit catches up."),
    phi=lambda: (f"Below the nets in {beats('phi')[0]} of {beats('phi')[1]} |η| bins and all 5 pT groups. Barrel "
                 f"{v('w_reco', 'phi', 'barrel'):.3f} mrad (nets {v('reco_reco', 'phi', 'barrel'):.3f}, FastFit {v('ff_reco', 'phi', 'barrel'):.3f})."),
    pt=lambda: ("{:.1f} to {:.1f}% of true pT in every pT group, against {:.1f} to {:.1f}% for the nets. Barrel {:.2f}% (nets {:.2f}%)."
                .format(min(OV["pt"]["w_reco"]["pt"]), max(OV["pt"]["w_reco"]["pt"]), min(OV["pt"]["reco_reco"]["pt"]),
                        max(OV["pt"]["reco_reco"]["pt"]), v("w_reco", "pt", "barrel"), v("reco_reco", "pt", "barrel"))),
    eta=lambda: ("Below the nets in every |η| bin, about half up to |η| 2.2; per pT group {:.0f} to {:.0f}×10⁻⁴ against {:.0f} to {:.0f}×10⁻⁴."
                 .format(min(OV["eta"]["w_reco"]["pt"]), max(OV["eta"]["w_reco"]["pt"]), min(OV["eta"]["reco_reco"]["pt"]),
                         max(OV["eta"]["reco_reco"]["pt"]))),
)
TITLE = dict(d0=("d0", "{:.0f}", " µm"), z0=("z0", "{:.3g}", " mm"), phi=("φ", "{:.3g}", " mrad"), pt=("pT", "{:.3g}", "%"),
             eta=("η", "{:.3g}", "×10⁻⁴"))
for t in ("d0", "z0", "phi", "pt", "eta"):
    sym, f, unit = TITLE[t]
    unit_of = {"pt": "% of true pT", "eta": "10⁻⁴"}.get(t, unit.strip())
    title = f"{sym}: weighted fit {f.format(v('w_reco', t))}{unit}, nets {f.format(v('reco_reco', t))}, FastFit {f.format(v('ff_reco', t))}"
    s = new(title, notes(
        f"1σ resolution of {sym} against the true |η| (all pT, 0.2 bins, at least 20 tracks) and against the true pT group (all |η|), "
        "for FastFit (grey), the nets retrained on reco hits (pink) and the error-weighted fit (green); same reco hits, same test "
        "tracks, log scale. " + W_DEF,
        f"All tracks: weighted fit {v('w_reco', t):.4g}, nets {v('reco_reco', t):.4g}, FastFit {v('ff_reco', t):.4g} "
        f"({unit_of}). Barrel: {v('w_reco', t, 'barrel'):.4g}, {v('reco_reco', t, 'barrel'):.4g}, "
        f"{v('ff_reco', t, 'barrel'):.4g}. |η| ≥ 0.9: {v('w_reco', t, 'endcap'):.4g}, {v('reco_reco', t, 'endcap'):.4g}, "
        f"{v('ff_reco', t, 'endcap'):.4g}. Per pT group (0-30, 30-65, 65-100, 100-135, ≥135 GeV), weighted fit: "
        + ", ".join(f"{x:.3g}" for x in OV[t]["w_reco"]["pt"]) + "; nets: " + ", ".join(f"{x:.3g}" for x in OV[t]["reco_reco"]["pt"])
        + (". Above |η| ≈ 2.2 the tracks carry only PS hits (sensors_counts), so FastFit's equal weights no longer mix in the "
           "1.45 cm 2S errors." if t in ("z0", "eta") else ".")))
    figure(s, f"ov3_{t}.png", TAKE[t](), w=11.2, y=1.45, size=16)
prs.save(OUT)
print("saved", len(prs.slides), "slides to", OUT)
