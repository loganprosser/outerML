"""Put the new slides of 'reco final - fall26 (repaired).pptx' in their places (by title), Kalman slides last:
  ... 'What each net is given', the 2 input slides (slides_s5b.py), the step-5 per-parameter slides, 'Small additions', the box slide,
  the limit slide, the 2 step-8 slides, the 3 best-model slides, 'Where the two Kalman filters come from', 'Same stubs' (id 296), the
  2 stub slides (slides_stubs.py).
  python assemble.py IN OUT      IN = the deck with all new slides appended (slides_s67 -> s8 -> s5b -> slides_best -> slides_stubs)
"""
import sys

from pptx import Presentation

IN, OUT = sys.argv[1:3]
prs = Presentation(IN)
lst = prs.slides._sldIdLst
els = list(lst)
title = {el.id: (s.shapes.title.text if s.shapes.title is not None else "") for el, s in zip(els, prs.slides)}
byid = {el.id: el for el in els}
first = lambda pre: next(i for i, t in title.items() if t.startswith(pre))
orig = [el.id for el in els if el.id <= 296]
inputs = [first("Giving the nets the hit errors"), first("All inputs:")]
s8 = [first("Bigger nets"), first("Best fit + a small net")]
best = [first("Best model vs pT"), first("The errors follow the limit"), first("The tails:")]
cut = orig.index(289)
order = (orig[:cut + 1] + inputs + [i for i in orig[cut + 1:] if i != 296] + [first("Overlapping strips as boxes"), first("The limit:")]
         + s8 + best + [first("Where the two Kalman filters"), 296, first("What a stub carries"), first("Same stubs: no bin worse")])
assert sorted(order) == sorted(byid), "a slide is missing or doubled"
for el in els:
    lst.remove(el)
for i in order:
    lst.append(byid[i])
prs.save(OUT)
for k, s in enumerate(prs.slides, 1):
    if k > 32:
        print(k, s.shapes.title.text[:70])
