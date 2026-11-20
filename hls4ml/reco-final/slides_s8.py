"""Step 8 of 'reco final - fall26.pptx': bigger nets and the limit. Two slides: where making the nets bigger stops helping (sizescan.py:
size_scan.png), and the best fit + a small net against the Cramér-Rao limit (table). Built on the deck's own template (BASE, read only).
  python slides_s8.py BASE OUT            BASE + the two slides (insert into the deck; never a deck PowerPoint has open)
  python slides_s8.py BASE OUT --only-new only the two slides, to paste into the open deck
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
HEX = lambda h: RGBColor.from_string(h.lstrip("#"))
BLUE, PINK, GREY, DARK = HEX("#0072B2"), HEX("#CC79A7"), HEX("#A6A6A6"), HEX("#404040")
X0, W0 = 0.95, 11.45
prs = Presentation(BASE)
N_OLD = len(prs.slides)
TITLE_ONLY = next(l for l in prs.slide_layouts if l.name == "Title Only")
exec(open(HERE / "helpers.py").read())  # figure(), pic(), bullets(), text(), table(), notes()
REF_NOTES = next(s for s in prs.slides if s.slide_id == 270).notes_slide.shapes._spTree
SS = json.loads((RECO / "reco-wnets" / "size_scan.json").read_text())
RN = json.loads((RECO / "reco-nn" / "results.json").read_text())
CR = json.loads((RECO / "reco-hitmodel" / "crlb_summary.json").read_text())["cls+fpga"]["ms"]
LIN = json.loads((RECO / "reco-study" / "lin.json").read_text())["cost"]
T5 = ("d0", "z0", "phi", "pt", "eta")
UM = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)
SYM = dict(d0=("d0", "µm"), z0=("z0", "mm"), phi=("φ", "mrad"), pt=("pT", "% of pT"), eta=("η", "10⁻⁴"))
S8 = "Step 8 · bigger nets and the limit"
KNEE = {t: next(b for b in SS["knee"][t]["best_by_size"] if b["size"] == SS["knee"][t]["size"]) for t in T5}
NET16 = {t: UM[t] * RN["nets"]["16x16"]["fit"][t]["mean3"]["all"] for t in T5}
LIM = {t: UM[t] * CR[t]["all"] for t in T5}
W_FIT, BEST_FIT = LIN["lower"]["odr 2 steps"], LIN["both"]["odr 2 steps + removal"]  # DSPs of the fits (multiply counts)
D16 = 105  # a 16x16 net on the best fit's 14 outputs (reco-nn/tables.md; train.py dsp(14, (16, 16)))
f3 = lambda v: f"{v:.{max(0, 2 - int(__import__('math').floor(__import__('math').log10(abs(v)))))}f}"  # 3 significant figures, trailing zeros kept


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
    text(s, X0, 0.22, W0, 0.4, [(S8, "")], 12, GREY, align=PP_ALIGN.RIGHT)
    return s


s = new("Bigger nets: the gain stops at 16×16 to 64×64", notes(
    "1σ resolution against the DSPs of the net, per parameter: nets on FastFit inputs (no weighted fit, grey), nets on the weighted "
    "fit (green: per size the input set with the best holdout result, 10-seed mean, ± the seed spread; the ring marks where no "
    "larger size gains more than that spread on the holdout), nets on the best fit (orange, its 14 outputs only, 3-seed mean). "
    "Lines: each fit alone, and the Cramér-Rao limit with the best fit's hits.",
    "Weighted fit, best set per size (test, DSPs of net + inputs): " + "; ".join(
        f"{SYM[t][0]} " + ", ".join(f"{b['size']} {f3(b['test'])} ({b['dsp']})" for b in SS["knee"][t]["best_by_size"]) for t in T5)
    + ". Larger sizes overfit (several are worse at 128×128 than at 64×64). Best fit: d0 "
    + ", ".join(f"{s_} {RN['nets'][s_]['fit']['d0']['mean3']['all']:.1f}" for s_ in ("8x8", "16x16", "32x32", "256x128"))
    + " µm. Nets on FastFit inputs stay at 186 to 203 µm in d0 at any size. reco/reco-wnets/size_scan.md, reco/reco-nn/README.md."))
figure(s, "size_scan.png", f"On the weighted fit the gain stops at 16×16 (pT), 32×32 (z0, φ, η) and 64×64 (d0, "
       f"{f3(KNEE['d0']['test'])} µm at {KNEE['d0']['dsp']:,} DSPs). On the best fit the nets are flat from 40 DSPs: on the limit for d0 and pT, about 10% above it for z0, φ "
       "and η.",
       w=11.45, y=1.55, size=17)

rows = [["Parameter", "Weighted fit + net\n(where size stops helping)", "Best fit +\n16×16 net", "Limit (Cramér-Rao)"]]
for t in T5:
    rows.append([f"{SYM[t][0]} [{SYM[t][1]}]", f"{f3(KNEE[t]['test'])}  ({KNEE[t]['size'].replace('x', '×')})", f3(NET16[t]), f3(LIM[t])])
cost_w = W_FIT + sum(KNEE[t]["dsp"] for t in T5)
cost_b = BEST_FIT + 5 * D16
rows.append(["DSPs, fit + nets", f"{W_FIT} + {sum(KNEE[t]['dsp'] for t in T5):,} = {cost_w:,}", f"{BEST_FIT:,} + {5 * D16} = {cost_b:,}", ""])
s = new("Best fit + a small net: at the limit for d0 and pT", notes(
    "Per parameter: the weighted fit with its correction net at the size where bigger stops helping; the best fit (both sensors, "
    "drop the worst hit, best cluster, cluster-width errors) with a 16×16 net on its outputs; the Cramér-Rao limit for the best "
    "fit's hits (measured cluster errors + multiple scattering); 1σ on the 12,126 muon test tracks.",
    f"Costs are multiply counts, not synthesis: weighted fit {W_FIT} DSPs (lower sensor, 2 Gauss-Newton steps), best fit "
    f"{BEST_FIT:,} (both sensors, 2 steps + one hit removal + 1 step; reco-study/lin.json). Best fit + net slightly under the "
    f"limit in d0 ({f3(NET16['d0'])} vs {f3(LIM['d0'])} µm) is inside the test set's statistical noise (1-2%). Caveats: the best cluster is chosen among candidates found by truth "
    "matching in this sample; dropping the worst hit hurt on the official stubs unless judged with the scattering fit; these are "
    "high-pT muons (median 45 GeV); at low pT multiple scattering dominates and nothing here was re-tuned. reco/reco-nn, "
    "reco/reco-hitmodel/README.md."))
table(s, X0, 1.7, W0, rows, size=16, col_w=[2.5, 4.0, 2.55, 2.4])
bullets(s, X0, 5.05, W0, [f"The best fit with small nets is better everywhere and cheaper: {cost_b:,} DSPs against {cost_w:,}.",
                          "d0 and pT are at the limit; z0, φ and η sit about 10% above it. Bigger nets cannot close that."], size=17, h=1.0)

if ONLY_NEW:  # keep only the two new slides (added first, so their part names do not clash)
    for sld in list(prs.slides._sldIdLst)[:N_OLD]:
        prs.part.drop_rel(sld.rId)
        prs.slides._sldIdLst.remove(sld)
prs.save(OUT)
print("saved", len(prs.slides), "slides to", OUT, "| costs", cost_w, cost_b, "| knee", {t: (KNEE[t]["size"], round(KNEE[t]["test"], 4)) for t in T5})
