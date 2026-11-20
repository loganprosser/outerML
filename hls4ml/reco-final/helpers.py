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


def notes(plot, numbers):
    """speaker notes: what the plot (or slide) shows, then the numbers and details behind it"""
    return f"WHAT THE SLIDE SHOWS. {plot}\n\nNUMBERS AND DETAILS. {numbers}"


def figure(s, name, takeaway, w=10.0, y=1.55, size=18):
    """the standard plot slide: plot centred in the content column, the takeaway right under it"""
    with Image.open(PLOTS / name) as im:
        h = w * im.height / im.width
    pic(s, name, X0 + (W0 - w) / 2, y, w)
    bullets(s, X0, y + h + 0.06, W0, [takeaway], size=size, h=0.7)

