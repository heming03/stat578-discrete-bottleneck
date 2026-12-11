"""A small PowerPoint (.pptx) writer that needs nothing but the standard library and Pillow.

The canvas is 1920 x 1080 "px" (13.333 x 7.5 in), 1 px = 0.5 pt = 6350 EMU, so a font of 30 px is 15 pt.  Pillow measures the
text with Georgia and Arial (installed on every Mac and Windows machine) so that boxes can be sized from their content; the
file itself stores ordinary editable text boxes, rounded rectangles, pictures, tables and arrows, plus the speaker notes in
the notes pane.  Used by beamer/make_presenter_pptx.py (and by the first version of the talk, old_v1/make_pptx.py); it is not a general-purpose library.
"""
import datetime
import html
import os
import re
import zipfile
from xml.sax.saxutils import escape

from PIL import Image, ImageFont

PX = 6350
CANVAS_W, CANVAS_H = 1920, 1080

SERIF, SANS = "Georgia", "Arial"
FONT_DIR = "/System/Library/Fonts/Supplemental/"
FONT_FILES = {
    (SANS, 0, 0): "Arial.ttf", (SANS, 1, 0): "Arial Bold.ttf", (SANS, 0, 1): "Arial Italic.ttf", (SANS, 1, 1): "Arial Bold Italic.ttf",
    (SERIF, 0, 0): "Georgia.ttf", (SERIF, 1, 0): "Georgia Bold.ttf", (SERIF, 0, 1): "Georgia Italic.ttf", (SERIF, 1, 1): "Georgia Bold Italic.ttf",
}
_FONTS = {}


def emu(px):
    return int(round(px * PX))


def get_font(face, size, bold, italic):
    key = (face, round(size, 2), int(bool(bold)), int(bool(italic)))
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(FONT_DIR + FONT_FILES[(face, key[2], key[3])], size)
    return _FONTS[key]


# ---------------------------------------------------------------------------------------------------------------- text
class Run:
    __slots__ = ("text", "face", "size", "bold", "italic", "color", "spc", "base")

    def __init__(self, text, face, size, bold, italic, color, spc=0, base=0):
        self.text, self.face, self.size, self.bold, self.italic, self.color, self.spc, self.base = text, face, size, bold, italic, color, spc, base

    @property
    def measure_size(self):
        return self.size * (0.66 if self.base else 1.0)


_TAG = re.compile(r"(<b>|</b>|<i>|</i>|<br>|<sup>|</sup>|<sub>|</sub>|<c=[0-9A-Fa-f]{6}>|</c>)")


def parse_markup(s, face, size, bold, italic, color, spc):
    """'<b>bold</b> plain<br>next <i>it</i> x<sup>2</sup> <c=B5560F>orange</c>' -> list of Run."""
    runs, b, i, base = [], bold, italic, 0
    colors = [color]
    for tok in _TAG.split(s):
        if not tok:
            continue
        if tok == "<b>":
            b = True
        elif tok == "</b>":
            b = bold
        elif tok == "<i>":
            i = True
        elif tok == "</i>":
            i = italic
        elif tok == "<br>":
            runs.append(Run("\n", face, size, b, i, colors[-1], spc))
        elif tok == "<sup>":
            base = 30
        elif tok == "<sub>":
            base = -25
        elif tok in ("</sup>", "</sub>"):
            base = 0
        elif tok.startswith("<c="):
            colors.append(tok[3:9].upper())
        elif tok == "</c>":
            if len(colors) > 1:
                colors.pop()
        else:
            runs.append(Run(html.unescape(tok), face, size, b, i, colors[-1], spc, base))
    return runs


class Para:
    """One paragraph: markup with <b>, <i>, <br>, <sup>, <sub>, <c=RRGGBB>; size in px; line = line pitch / size; after = px."""

    def __init__(self, markup, size=30, line=1.4, face=SANS, bold=False, italic=False, color="3E4A57", align="l", after=0, spc=0):
        self.size, self.line_px, self.align, self.after = size, size * line, align, after
        self.runs = parse_markup(markup, face, size, bold, italic, color, spc)
        self.base_run = Run("", face, size, bold, italic, color, spc)


_TOKEN = re.compile(r"(\n|[ \t]+|[^ \t\n]+)")


def count_lines(runs, width):
    """Greedy wrapping with real font metrics -> (number of lines, widest line)."""
    lines, cur, widest = 1, 0.0, 0.0
    for r in runs:
        f = get_font(r.face, r.measure_size, r.bold, r.italic)
        for tok in _TOKEN.findall(r.text):
            if tok == "\n":
                widest = max(widest, cur)
                lines, cur = lines + 1, 0.0
            elif tok.isspace():
                if cur > 0:
                    cur += f.getlength(" ") * len(tok)
            else:
                w = f.getlength(tok) + r.spc * len(tok)
                if cur > 0 and cur + w > width:
                    widest = max(widest, cur)
                    lines, cur = lines + 1, w
                else:
                    cur += w
    return lines, max(widest, cur)


SAFETY = 0.98          # wrap a little earlier than the box edge: PowerPoint's metrics differ slightly from Pillow's


def paras_height(paras, width):
    """Height in px of the paragraphs wrapped at `width`; also the widest line (to catch a word that does not fit)."""
    total, widest = 0.0, 0.0
    for k, p in enumerate(paras):
        n, wd = count_lines(p.runs, width * SAFETY)
        total += n * p.line_px + (p.after if k < len(paras) - 1 else 0)
        widest = max(widest, wd)
    return total, widest


# --------------------------------------------------------------------------------------------------------------- shapes
class Shape:
    def __init__(self, kind, x, y, w, h, **kw):
        self.kind, self.x, self.y, self.w, self.h = kind, x, y, w, h
        self.fill, self.line, self.lw, self.radius = kw.get("fill"), kw.get("line"), kw.get("lw", 2), kw.get("radius", 0)
        self.paras, self.anchor, self.ins = kw.get("paras") or [], kw.get("anchor", "t"), kw.get("ins", (0, 0, 0, 0))
        self.name, self.alt, self.path, self.table = kw.get("name"), kw.get("alt", ""), kw.get("path"), kw.get("table")
        self.ph, self.pts, self.field, self.arrow = kw.get("ph"), kw.get("pts"), kw.get("field"), kw.get("arrow", True)
        self.fit = kw.get("fit", "contain")

    @property
    def bottom(self):
        return self.y + self.h

    @property
    def right(self):
        return self.x + self.w


class Slide:
    def __init__(self, deck, bg=None, notes="", hidden=False, label=""):
        self.deck, self.bg, self.notes, self.hidden, self.label = deck, bg, notes, hidden, label
        self.shapes = []
        self.warnings = []

    # -- text and boxes
    def text(self, x, y, w, paras, h=None, anchor="t", ins=(0, 0, 0, 0), fill=None, line=None, lw=2, radius=0, name=None, min_h=0, slack=6):
        """A box with text.  Without `h` the height is measured from the content (plus `slack`) and at least `min_h`."""
        inner = w - ins[0] - ins[2]
        need, widest = paras_height(paras, inner)
        if widest > inner + 0.5:
            self.warnings.append("%s: a word is wider than its box (%.0f > %.0f px): %s" % (self.label, widest, inner, paras[0].runs[0].text[:40]))
        full = need + ins[1] + ins[3] + slack
        if h is None:
            h = max(full, min_h)
        elif full > h + 1:
            self.warnings.append("%s: text needs %.0f px but the box is %.0f px: %s" % (self.label, full, h, paras[0].runs[0].text[:40]))
        s = Shape("box", x, y, w, h, paras=paras, anchor=anchor, ins=ins, fill=fill, line=line, lw=lw, radius=radius, name=name or "Text")
        self.shapes.append(s)
        return s

    def box(self, x, y, w, h, fill=None, line=None, lw=2, radius=0, name=None):
        s = Shape("box", x, y, w, h, fill=fill, line=line, lw=lw, radius=radius, name=name or "Shape")
        self.shapes.append(s)
        return s

    def title(self, x, y, w, h, paras, name="Title"):
        s = Shape("box", x, y, w, h, paras=paras, ph="title", name=name)
        need, widest = paras_height(paras, w)
        if need > h + 1 or widest > w:
            self.warnings.append("%s: the title needs %.0f px (box %.0f)" % (self.label, need, h))
        self.shapes.append(s)
        return s

    def image(self, path, x, y, w, h, alt, fit="contain", name=None):
        im = Image.open(path)
        iw, ih = im.size
        if fit == "contain":
            k = min(w / iw, h / ih)
            nw, nh = iw * k, ih * k
            x, y, w, h = x + (w - nw) / 2, y + (h - nh) / 2, nw, nh
        s = Shape("img", x, y, w, h, path=path, alt=alt, name=name or "Picture")
        self.shapes.append(s)
        return s

    def arrow(self, x1, y1, x2, y2, color="3E4A57", lw=3, name="Arrow"):
        s = Shape("arrow", min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1), line=color, lw=lw, pts=(x1, y1, x2, y2), name=name)
        self.shapes.append(s)
        return s

    def table(self, x, y, col_w, rows, header=True, name="Table", pad=(16, 10), size=30, hdr_color="17212B", rule="D9D3C4", fill=None, row_min=0):
        """rows: list of rows; a cell is a list of Para (or a markup string).  Returns the Shape (height measured)."""
        cells, heights = [], []
        for ri, row in enumerate(rows):
            crow, rh = [], 0.0
            for ci, c in enumerate(row):
                paras = c if isinstance(c, list) else [Para(c, size=size, line=1.3, bold=(header and ri == 0), color=hdr_color if (header and ri == 0) else "3E4A57")]
                need, widest = paras_height(paras, col_w[ci] - 2 * pad[0])
                if widest > col_w[ci] - 2 * pad[0] + 0.5:
                    self.warnings.append("%s: a table word does not fit: %s" % (self.label, paras[0].runs[0].text[:30]))
                rh = max(rh, need + 2 * pad[1] + 4)
                crow.append(paras)
            cells.append(crow)
            heights.append(max(rh, row_min))
        s = Shape("table", x, y, sum(col_w), sum(heights), table=dict(cells=cells, cols=col_w, rows=heights, pad=pad, header=header, rule=rule, fill=fill), name=name)
        self.shapes.append(s)
        return s

    def check_bounds(self, bottom=952, right=1792):
        """Warn about content that runs into the footer band or past the right margin."""
        for s in self.shapes:
            if s.name in ("Source", "Slide number"):
                continue
            if s.bottom > bottom + 0.5:
                self.warnings.append("%s: '%s' ends at y=%.0f (limit %d)" % (self.label, s.name, s.bottom, bottom))
            if s.right > right + 0.5:
                self.warnings.append("%s: '%s' ends at x=%.0f (limit %d)" % (self.label, s.name, s.right, right))

    def footer(self, text, dark=False):
        color = "8FA0B0" if dark else "66717D"
        self.text(128, 984, 1500, [Para(text, size=24, line=1.2, color=color)], h=38, name="Source")
        s = Shape("box", 1692, 984, 100, 38, paras=[Para("", size=24, line=1.2, color=color, align="r")], field="slidenum", name="Slide number")
        self.shapes.append(s)


class Deck:
    def __init__(self, title="Talk", author=""):
        self.title, self.author, self.slides = title, author, []

    def slide(self, **kw):
        s = Slide(self, **kw)
        self.slides.append(s)
        return s

    # ------------------------------------------------------------------------------------------------------- writing
    def save(self, path):
        W = _Writer(self)
        W.write(path)


# ------------------------------------------------------------------------------------------------------------------ XML
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
GRP = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/>'
       '<a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>')

PALETTE = dict(dk1="17212B", lt1="FFFFFF", dk2="3E4A57", lt2="F7F5EF", accent1="1F5F8B", accent2="B5560F", accent3="66717D",
               accent4="F0A55F", accent5="D9D3C4", accent6="16212B", hlink="1F5F8B", folHlink="66717D")


def theme_xml(name):
    clr = "".join('<a:%s><a:srgbClr val="%s"/></a:%s>' % (k, v, k) for k, v in PALETTE.items())
    ln = ('<a:ln w="%d" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/>'
          '<a:miter lim="800000"/></a:ln>')
    solid = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    return (XML + '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="%s"><a:themeElements>'
            '<a:clrScheme name="%s">%s</a:clrScheme>'
            '<a:fontScheme name="%s"><a:majorFont><a:latin typeface="%s"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>'
            '<a:minorFont><a:latin typeface="%s"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme>'
            '<a:fmtScheme name="%s"><a:fillStyleLst>%s%s%s</a:fillStyleLst><a:lnStyleLst>%s%s%s</a:lnStyleLst>'
            '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle>'
            '<a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst>%s%s%s</a:bgFillStyleLst></a:fmtScheme>'
            '</a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/></a:theme>'
            % (name, name, clr, name, SERIF, SANS, name, solid, solid, solid, ln % 6350, ln % 12700, ln % 19050, solid, solid, solid))


def fill_xml(color):
    return '<a:solidFill><a:srgbClr val="%s"/></a:solidFill>' % color if color else "<a:noFill/>"


def line_xml(color, lw):
    if not color:
        return "<a:ln><a:noFill/></a:ln>"
    return '<a:ln w="%d"><a:solidFill><a:srgbClr val="%s"/></a:solidFill></a:ln>' % (emu(lw), color)


def run_xml(r, field=None):
    sz = int(round(r.size * 50))
    if r.text == "\n":
        return '<a:br><a:rPr lang="en-US" sz="%d" dirty="0"/></a:br>' % sz
    attrs = 'lang="en-US" sz="%d" b="%d" i="%d" dirty="0"' % (sz, int(r.bold), int(r.italic))
    if r.spc:
        attrs += ' spc="%d"' % int(round(r.spc * 50))
    if r.base:
        attrs += ' baseline="%d"' % (r.base * 1000)
    props = ('<a:rPr %s><a:solidFill><a:srgbClr val="%s"/></a:solidFill><a:latin typeface="%s"/><a:cs typeface="%s"/></a:rPr>'
             % (attrs, r.color, r.face, r.face))
    if field:
        return '<a:fld id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="%s">%s<a:t>%s</a:t></a:fld>' % (field, props, escape(r.text or "1"))
    return "<a:r>%s<a:t>%s</a:t></a:r>" % (props, escape(r.text))


def para_xml(p, field=None):
    algn = {"l": "l", "ctr": "ctr", "r": "r"}[p.align]
    ppr = ('<a:pPr marL="0" indent="0" algn="%s"><a:lnSpc><a:spcPts val="%d"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef>'
           '<a:spcAft><a:spcPts val="%d"/></a:spcAft><a:buNone/></a:pPr>' % (algn, int(round(p.line_px * 50)), int(round(p.after * 50))))
    if field:
        r0 = p.base_run
        return "<a:p>%s%s</a:p>" % (ppr, run_xml(Run("1", r0.face, r0.size, r0.bold, r0.italic, r0.color), field))
    body = "".join(run_xml(r) for r in p.runs)
    if not body:
        body = '<a:endParaRPr lang="en-US" sz="%d" dirty="0"/>' % int(round(p.size * 50))
    return "<a:p>%s%s</a:p>" % (ppr, body)


def body_xml(s, placeholder=False):
    ins = s.ins
    if placeholder:
        bp = '<a:bodyPr lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr>'
    else:
        bp = ('<a:bodyPr wrap="square" lIns="%d" tIns="%d" rIns="%d" bIns="%d" rtlCol="0" anchor="%s"><a:noAutofit/></a:bodyPr>'
              % (emu(ins[0]), emu(ins[1]), emu(ins[2]), emu(ins[3]), s.anchor))
    return "<p:txBody>%s<a:lstStyle/>%s</p:txBody>" % (bp, "".join(para_xml(p, s.field) for p in s.paras))


def xfrm(x, y, w, h, tag="a:xfrm", extra=""):
    return '<%s%s><a:off x="%d" y="%d"/><a:ext cx="%d" cy="%d"/></%s>' % (tag, extra, emu(x), emu(y), emu(w), emu(h), tag)


class _Writer:
    def __init__(self, deck):
        self.deck = deck
        self.parts = {}
        self.media = {}          # source path -> name in the package

    def add(self, name, xml):
        self.parts[name] = xml.encode("utf-8") if isinstance(xml, str) else xml

    # -- one slide's shapes
    def shapes_xml(self, slide, rels):
        out, sid = [], 2
        for s in slide.shapes:
            name = escape(s.name or "Shape", {'"': "&quot;"}) + " %d" % (sid - 1)
            if s.kind == "box":
                if s.ph == "title":
                    out.append('<p:sp><p:nvSpPr><p:cNvPr id="%d" name="%s"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
                               '<p:spPr>%s</p:spPr>%s</p:sp>' % (sid, name, xfrm(s.x, s.y, s.w, s.h), body_xml(s, placeholder=True)))
                else:
                    txbox = ' txBox="1"' if (s.paras and not s.fill and not s.line) else ""
                    if s.radius:
                        adj = min(50000, int(s.radius / max(1.0, min(s.w, s.h)) * 100000))
                        geom = '<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val %d"/></a:avLst></a:prstGeom>' % adj
                    else:
                        geom = '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
                    sp = '<p:spPr>%s%s%s%s</p:spPr>' % (xfrm(s.x, s.y, s.w, s.h), geom, fill_xml(s.fill), line_xml(s.line, s.lw))
                    tx = body_xml(s) if (s.paras or s.field) else ""
                    out.append('<p:sp><p:nvSpPr><p:cNvPr id="%d" name="%s"/><p:cNvSpPr%s/><p:nvPr/></p:nvSpPr>%s%s</p:sp>' % (sid, name, txbox, sp, tx))
            elif s.kind == "img":
                if s.path not in self.media:
                    ext = os.path.splitext(s.path)[1].lower()
                    self.media[s.path] = "image%d%s" % (len(self.media) + 1, ext)
                    self.add("ppt/media/" + self.media[s.path], open(s.path, "rb").read())
                rid = "rId%d" % (len(rels) + 1)
                rels.append((rid, REL + "/image", "../media/" + self.media[s.path]))
                out.append('<p:pic><p:nvPicPr><p:cNvPr id="%d" name="%s" descr="%s"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
                           '<p:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>%s<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
                           % (sid, name, escape(s.alt, {'"': "&quot;"}), rid, xfrm(s.x, s.y, s.w, s.h)))
            elif s.kind == "arrow":
                x1, y1, x2, y2 = s.pts
                extra = (' flipH="1"' if x2 < x1 else "") + (' flipV="1"' if y2 < y1 else "")
                out.append('<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="%d" name="%s"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>%s<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom>'
                           '<a:ln w="%d"><a:solidFill><a:srgbClr val="%s"/></a:solidFill><a:tailEnd type="triangle" w="med" len="med"/></a:ln></p:spPr></p:cxnSp>'
                           % (sid, name, xfrm(s.x, s.y, s.w, s.h, extra=extra), emu(s.lw), s.line))
            elif s.kind == "table":
                out.append(self.table_xml(s, sid, name))
            sid += 1
        return "".join(out)

    def table_xml(self, s, sid, name):
        t = s.table
        grid = "".join('<a:gridCol w="%d"/>' % emu(w) for w in t["cols"])
        rows = []
        for ri, (row, rh) in enumerate(zip(t["cells"], t["rows"])):
            tcs = []
            for ci, paras in enumerate(row):
                head = t["header"] and ri == 0
                rule = t["rule"]
                bottom = ('<a:lnB w="%d" cap="flat" cmpd="sng"><a:solidFill><a:srgbClr val="%s"/></a:solidFill></a:lnB>' % (emu(3 if head else 1.5), "17212B" if head else rule))
                nolines = "".join('<a:%s w="12700"><a:noFill/></a:%s>' % (k, k) for k in ("lnL", "lnR", "lnT"))
                cellfill = fill_xml(t["fill"])
                tcpr = ('<a:tcPr marL="%d" marR="%d" marT="%d" marB="%d" anchor="ctr">%s%s%s</a:tcPr>'
                        % (emu(t["pad"][0]), emu(t["pad"][0]), emu(t["pad"][1]), emu(t["pad"][1]), nolines, bottom, cellfill))
                txb = '<a:txBody><a:bodyPr/><a:lstStyle/>%s</a:txBody>' % "".join(para_xml(p) for p in paras)
                tcs.append("<a:tc>%s%s</a:tc>" % (txb, tcpr))
            rows.append('<a:tr h="%d">%s</a:tr>' % (emu(rh), "".join(tcs)))
        return ('<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="%d" name="%s"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
                '%s<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr firstRow="1"/><a:tblGrid>%s</a:tblGrid>%s</a:tbl></a:graphicData></a:graphic></p:graphicFrame>'
                % (sid, name, xfrm(s.x, s.y, s.w, s.h, tag="p:xfrm"), grid, "".join(rows)))

    # -- notes
    def notes_paragraphs(self, text):
        paras = [t.strip() for t in text.split("\n") if t.strip()]
        return "".join('<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>%s</a:t></a:r></a:p>' % escape(t) for t in paras) or '<a:p><a:endParaRPr lang="en-US"/></a:p>'

    def write(self, path):
        d, n = self.deck, len(self.deck.slides)
        # content types
        ct = [XML, '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
              '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>',
              '<Default Extension="jpg" ContentType="image/jpeg"/><Default Extension="jpeg" ContentType="image/jpeg"/>']
        ov = lambda part, typ: ct.append('<Override PartName="%s" ContentType="application/vnd.openxmlformats-officedocument.%s+xml"/>' % (part, typ))
        ov("/ppt/presentation.xml", "presentationml.presentation.main")
        ov("/ppt/slideMasters/slideMaster1.xml", "presentationml.slideMaster")
        ov("/ppt/slideLayouts/slideLayout1.xml", "presentationml.slideLayout")
        ov("/ppt/notesMasters/notesMaster1.xml", "presentationml.notesMaster")
        ov("/ppt/theme/theme1.xml", "theme")
        ov("/ppt/theme/theme2.xml", "theme")
        ov("/ppt/presProps.xml", "presentationml.presProps")
        ov("/ppt/tableStyles.xml", "presentationml.tableStyles")
        for k in range(1, n + 1):
            ov("/ppt/slides/slide%d.xml" % k, "presentationml.slide")
            ov("/ppt/notesSlides/notesSlide%d.xml" % k, "presentationml.notesSlide")
        ct.append('<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>')
        ov("/docProps/app.xml", "extended-properties")
        ct.append("</Types>")
        self.add("[Content_Types].xml", "".join(ct))
        self.add("_rels/.rels", XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" Type="%s/officeDocument" Target="ppt/presentation.xml"/>'
                 '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
                 '<Relationship Id="rId3" Type="%s/extended-properties" Target="docProps/app.xml"/></Relationships>' % (REL, REL))
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.add("docProps/core.xml", XML + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                 'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
                 'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>%s</dc:title><dc:creator>%s</dc:creator><cp:lastModifiedBy>%s</cp:lastModifiedBy>'
                 '<dcterms:created xsi:type="dcterms:W3CDTF">%s</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">%s</dcterms:modified></cp:coreProperties>'
                 % (escape(d.title), escape(d.author), escape(d.author), now, now))
        self.add("docProps/app.xml", XML + '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
                 '<Application>Microsoft Office PowerPoint</Application><PresentationFormat>Widescreen</PresentationFormat><Slides>%d</Slides><Notes>%d</Notes></Properties>' % (n, n))
        # presentation
        sld_ids = "".join('<p:sldId id="%d" r:id="rId%d"/>' % (256 + k, 6 + k) for k in range(n))
        self.add("ppt/presentation.xml", XML + '<p:presentation %s saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
                 '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>%s</p:sldIdLst>'
                 '<p:sldSz cx="12192000" cy="6858000"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>' % (NS, sld_ids))
        rel = ['<Relationship Id="rId1" Type="%s/slideMaster" Target="slideMasters/slideMaster1.xml"/>' % REL,
               '<Relationship Id="rId2" Type="%s/notesMaster" Target="notesMasters/notesMaster1.xml"/>' % REL,
               '<Relationship Id="rId3" Type="%s/presProps" Target="presProps.xml"/>' % REL,
               '<Relationship Id="rId4" Type="%s/tableStyles" Target="tableStyles.xml"/>' % REL,
               '<Relationship Id="rId5" Type="%s/theme" Target="theme/theme1.xml"/>' % REL]
        rel += ['<Relationship Id="rId%d" Type="%s/slide" Target="slides/slide%d.xml"/>' % (5 + k, REL, k) for k in range(1, n + 1)]
        self.add("ppt/_rels/presentation.xml.rels", XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">%s</Relationships>' % "".join(rel))
        self.add("ppt/presProps.xml", XML + '<p:presentationPr %s/>' % NS)
        self.add("ppt/tableStyles.xml", XML + '<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>')
        self.add("ppt/theme/theme1.xml", theme_xml("Talk"))
        self.add("ppt/theme/theme2.xml", theme_xml("Talk notes"))
        # master and layout
        clrmap = ('<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" '
                  'accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>')
        title_sp = ('<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
                    '<p:spPr>%s<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
                    '<a:p><a:r><a:rPr lang="en-US"/><a:t>Click to edit the title</a:t></a:r></a:p></p:txBody></p:sp>' % xfrm(128, 160, 1664, 80))
        body_sp = ('<p:sp><p:nvSpPr><p:cNvPr id="3" name="Text Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>'
                   '<p:spPr>%s<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr lIns="0" tIns="0" rIns="0" bIns="0"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
                   '<a:p><a:pPr lvl="0"/><a:r><a:rPr lang="en-US"/><a:t>Click to edit the text</a:t></a:r></a:p></p:txBody></p:sp>' % xfrm(128, 300, 1664, 640))
        tx = ('<p:txStyles><p:titleStyle><a:lvl1pPr algn="l" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc>'
              '<a:spcBef><a:spcPct val="0"/></a:spcBef><a:buNone/><a:defRPr sz="3000" b="1" kern="1200"><a:solidFill><a:srgbClr val="17212B"/></a:solidFill>'
              '<a:latin typeface="+mj-lt"/><a:ea typeface="+mj-ea"/><a:cs typeface="+mj-cs"/></a:defRPr></a:lvl1pPr></p:titleStyle>'
              '<p:bodyStyle><a:lvl1pPr marL="0" indent="0" algn="l" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc>'
              '<a:spcBef><a:spcPts val="600"/></a:spcBef><a:buNone/><a:defRPr sz="1500" kern="1200"><a:solidFill><a:srgbClr val="3E4A57"/></a:solidFill>'
              '<a:latin typeface="+mn-lt"/><a:ea typeface="+mn-ea"/><a:cs typeface="+mn-cs"/></a:defRPr></a:lvl1pPr></p:bodyStyle>'
              '<p:otherStyle><a:defPPr><a:defRPr lang="en-US"/></a:defPPr></p:otherStyle></p:txStyles>')
        self.add("ppt/slideMasters/slideMaster1.xml", XML + '<p:sldMaster %s><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="F7F5EF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
                 '<p:spTree>%s%s%s</p:spTree></p:cSld>%s<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>%s</p:sldMaster>'
                 % (NS, GRP, title_sp, body_sp, clrmap, tx))
        self.add("ppt/slideMasters/_rels/slideMaster1.xml.rels", XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" Type="%s/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="%s/theme" Target="../theme/theme1.xml"/></Relationships>' % (REL, REL))
        self.add("ppt/slideLayouts/slideLayout1.xml", XML + '<p:sldLayout %s type="titleOnly" preserve="1"><p:cSld name="Title Only"><p:spTree>%s'
                 '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title 1"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:spPr/>'
                 '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US"/><a:t>Click to edit the title</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>'
                 '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>' % (NS, GRP))
        self.add("ppt/slideLayouts/_rels/slideLayout1.xml.rels", XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" Type="%s/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>' % REL)
        # notes master
        nm_img = ('<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr>'
                  '<p:nvPr><p:ph type="sldImg" idx="2"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="685800" y="1143000"/><a:ext cx="5486400" cy="3086100"/></a:xfrm>'
                  '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln w="12700"><a:solidFill><a:prstClr val="black"/></a:solidFill></a:ln></p:spPr></p:sp>')
        nm_body = ('<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" sz="quarter" idx="3"/></p:nvPr></p:nvSpPr>'
                   '<p:spPr><a:xfrm><a:off x="685800" y="4400550"/><a:ext cx="5486400" cy="3600450"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
                   '<p:txBody><a:bodyPr vert="horz" lIns="91440" tIns="45720" rIns="91440" bIns="45720" rtlCol="0"/><a:lstStyle/><a:p><a:pPr lvl="0"/>'
                   '<a:r><a:rPr lang="en-US"/><a:t>Click to edit the notes</a:t></a:r></a:p></p:txBody></p:sp>')
        nm_style = ('<p:notesStyle><a:lvl1pPr marL="0" algn="l" defTabSz="914400" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1"><a:defRPr sz="1400" kern="1200">'
                    '<a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:latin typeface="+mn-lt"/><a:ea typeface="+mn-ea"/><a:cs typeface="+mn-cs"/></a:defRPr></a:lvl1pPr></p:notesStyle>')
        self.add("ppt/notesMasters/notesMaster1.xml", XML + '<p:notesMaster %s><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>%s%s%s</p:spTree></p:cSld>%s%s</p:notesMaster>'
                 % (NS, GRP, nm_img, nm_body, clrmap, nm_style))
        self.add("ppt/notesMasters/_rels/notesMaster1.xml.rels", XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" Type="%s/theme" Target="../theme/theme2.xml"/></Relationships>' % REL)
        # slides and notes
        for k, slide in enumerate(d.slides, 1):
            rels = [("rId1", REL + "/slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", REL + "/notesSlide", "../notesSlides/notesSlide%d.xml" % k)]
            shapes = self.shapes_xml(slide, rels)
            bg = ('<p:bg><p:bgPr><a:solidFill><a:srgbClr val="%s"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>' % slide.bg) if slide.bg else ""
            show = ' show="0"' if slide.hidden else ""
            self.add("ppt/slides/slide%d.xml" % k, XML + '<p:sld %s%s><p:cSld>%s<p:spTree>%s%s</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
                     % (NS, show, bg, GRP, shapes))
            self.add("ppt/slides/_rels/slide%d.xml.rels" % k, XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">%s</Relationships>'
                     % "".join('<Relationship Id="%s" Type="%s" Target="%s"/>' % r for r in rels))
            self.add("ppt/notesSlides/notesSlide%d.xml" % k, XML + '<p:notes %s><p:cSld><p:spTree>%s'
                     '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
                     '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/>'
                     '<p:txBody><a:bodyPr/><a:lstStyle/>%s</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
                     % (NS, GRP, self.notes_paragraphs(slide.notes)))
            self.add("ppt/notesSlides/_rels/notesSlide%d.xml.rels" % k, XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                     '<Relationship Id="rId1" Type="%s/notesMaster" Target="../notesMasters/notesMaster1.xml"/><Relationship Id="rId2" Type="%s/slide" Target="../slides/slide%d.xml"/></Relationships>'
                     % (REL, REL, k))
        # zip ([Content_Types].xml first)
        names = ["[Content_Types].xml"] + sorted(k for k in self.parts if k != "[Content_Types].xml")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for nme in names:
                z.writestr(nme, self.parts[nme])


# ----------------------------------------------------------------------------------------------------------- HTML proof
def render_html(slide, out_path, canvas=(CANVAS_W, CANVAS_H)):
    """A proof of one slide in Chrome (same geometry, same fonts), used to look at the layout without PowerPoint."""
    def esc(t):
        return html.escape(t).replace("\n", "<br>")

    def run_html(r):
        if r.text == "\n":
            return "<br>"
        st = "font-family:%s;font-size:%spx;color:#%s;" % (r.face, r.size * (0.66 if r.base else 1), r.color)
        st += "font-weight:%s;" % ("700" if r.bold else "400") + ("font-style:italic;" if r.italic else "")
        if r.spc:
            st += "letter-spacing:%spx;" % r.spc
        if r.base:
            st += "vertical-align:%s;" % ("0.4em" if r.base > 0 else "-0.25em")
        return '<span style="%s">%s</span>' % (st, esc(r.text))

    def paras_html(paras):
        return "".join('<div style="line-height:%spx;text-align:%s;margin-bottom:%spx;white-space:pre-wrap">%s</div>'
                       % (p.line_px, {"l": "left", "ctr": "center", "r": "right"}[p.align], p.after, "".join(run_html(r) for r in p.runs)) for p in paras)

    out = ['<html><head><meta charset="utf-8"><style>body{margin:0;background:#%s;width:%dpx;height:%dpx;position:relative;overflow:hidden}'
           '.s{position:absolute;box-sizing:border-box;overflow:visible}table{border-collapse:collapse}td{vertical-align:middle;box-sizing:border-box}</style></head><body>'
           % (slide.bg or "F7F5EF", canvas[0], canvas[1])]
    for s in slide.shapes:
        geo = "left:%spx;top:%spx;width:%spx;height:%spx;" % (s.x, s.y, s.w, s.h)
        if s.kind == "box":
            st = geo
            if s.fill:
                st += "background:#%s;" % s.fill
            if s.line:
                st += "border:%spx solid #%s;" % (s.lw, s.line)
            if s.radius:
                st += "border-radius:%spx;" % s.radius
            ins = s.ins
            st += "padding:%spx %spx %spx %spx;" % (ins[1], ins[2], ins[3], ins[0])
            st += "display:flex;flex-direction:column;justify-content:%s;" % {"t": "flex-start", "ctr": "center", "b": "flex-end"}[s.anchor]
            if s.field:
                p0 = s.paras[0]
                r0 = p0.base_run
                body = paras_html([Para(str(slide.deck.slides.index(slide) + 1), size=r0.size, line=p0.line_px / r0.size, face=r0.face, color=r0.color, align=p0.align)])
            else:
                body = paras_html(s.paras)
            out.append('<div class="s" style="%s">%s</div>' % (st, body))
        elif s.kind == "img":
            out.append('<img class="s" style="%s" src="file://%s">' % (geo, s.path))
        elif s.kind == "arrow":
            x1, y1, x2, y2 = s.pts
            out.append('<svg class="s" style="left:0;top:0;width:%d;height:%d" viewBox="0 0 %d %d"><defs><marker id="m" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
                       '<path d="M0,0 L8,4 L0,8 z" fill="#%s"/></marker></defs><line x1="%s" y1="%s" x2="%s" y2="%s" stroke="#%s" stroke-width="%s" marker-end="url(#m)"/></svg>'
                       % (canvas[0], canvas[1], canvas[0], canvas[1], s.line, x1, y1, x2, y2, s.line, s.lw))
        elif s.kind == "table":
            t = s.table
            rows = []
            for ri, (row, rh) in enumerate(zip(t["cells"], t["rows"])):
                head = t["header"] and ri == 0
                tds = "".join('<td style="width:%spx;padding:0 %spx;border-bottom:%spx solid #%s">%s</td>'
                              % (t["cols"][ci], t["pad"][0], 3 if head else 1.5, "17212B" if head else t["rule"], paras_html(p)) for ci, p in enumerate(row))
                rows.append('<tr style="height:%spx">%s</tr>' % (rh, tds))
            out.append('<table class="s" style="%stable-layout:fixed;width:%spx">%s</table>' % (geo.replace("height:%spx;" % s.h, ""), s.w, "".join(rows)))
    out.append("</body></html>")
    open(out_path, "w").write("".join(out))
