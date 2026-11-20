"""Repair the user's 00:03 save of 'reco final - fall26.pptx': 15 pictures have bad CRCs (PowerPoint read them from a file I had
rewritten underneath it). Every part is copied from the damaged save except those pictures, which come from my clean step-3 copy,
matched by slide id and picture order. Writes a NEW file; the deck itself is not touched."""
import io
import re
import sys
import zipfile
import zlib

from PIL import Image

DAMAGED, CLEAN, OUT = sys.argv[1:4]


def raw(z, n):
    fp = z.open(z.getinfo(n))
    fp._expected_crc = None  # read the bytes as stored, CRC ignored
    return fp.read()


def slide_pics(z):
    """slide id -> [media part name of each picture, in the order the slide XML lists them]"""
    prs, rels = raw(z, "ppt/presentation.xml").decode(), raw(z, "ppt/_rels/presentation.xml.rels").decode()
    target = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="(slides/slide\d+\.xml)"', rels))
    target |= {a: b for b, a in re.findall(r'Target="(slides/slide\d+\.xml)"[^>]*Id="(rId\d+)"', rels)}
    out = {}
    for sid, rid in re.findall(r'<p:sldId id="(\d+)" r:id="(rId\d+)"', prs):
        part = "ppt/" + target[rid]
        srels = raw(z, part.replace("slides/", "slides/_rels/") + ".rels").decode()
        media = {a: b for a, b in re.findall(r'Id="(rId\d+)"[^>]*Target="\.\./media/([^"]+)"', srels)}
        media |= {a: b for b, a in re.findall(r'Target="\.\./media/([^"]+)"[^>]*Id="(rId\d+)"', srels)}
        embeds = re.findall(r'r:embed="(rId\d+)"', raw(z, part).decode())
        out[int(sid)] = ["ppt/media/" + media[e] for e in embeds if e in media]
    return out


dz, cz = zipfile.ZipFile(DAMAGED), zipfile.ZipFile(CLEAN)
bad = [n for n in dz.namelist() if (zlib.crc32(raw(dz, n)) & 0xFFFFFFFF) != dz.getinfo(n).CRC]
dp, cp = slide_pics(dz), slide_pics(cz)
fix = {}
for sid, pics in dp.items():
    for i, n in enumerate(pics):
        if n in bad:
            assert sid in cp and len(cp[sid]) == len(pics), f"slide {sid}: no clean twin for {n}"
            fix[n] = raw(cz, cp[sid][i])
missing = [n for n in bad if n not in fix]
assert not missing, f"damaged parts without a clean copy: {missing}"
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as out:
    for info in dz.infolist():
        data = fix.get(info.filename, raw(dz, info.filename))
        out.writestr(info.filename, data, compress_type=zipfile.ZIP_STORED if info.filename.endswith(".png") else zipfile.ZIP_DEFLATED)
for n, b in fix.items():
    Image.open(io.BytesIO(b)).verify()
print(f"{len(bad)} damaged parts, {len(fix)} replaced from the clean copy; wrote {OUT}")
