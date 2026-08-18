# -*- coding: utf-8 -*-
"""Editable PPTX master for the GRAPHICAL ABSTRACT (Figure 1), mirroring vision.ga_figure.
Colour-coded 4-stage banner with the THREE real-data charts embedded (Method / Result /
Application) and a PHOTO PLACEHOLDER in the Problem panel for the user to drop a real
occluded-petiole image. Export to PNG/PDF from PowerPoint if a pixel-perfect match is wanted;
otherwise the paper uses the matplotlib composite (paper_assets/figures/Fig1_graphical_abstract).

Run:  .venv/Scripts/python.exe -m vision.ga_pptx
"""
from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from PIL import Image

ABL = Path("data/ablation")
OUT = Path(r"C:\Users\admin\Desktop\robot\Fig1_graphical_abstract.pptx")

NAVY_D = RGBColor(0x0B, 0x3D, 0x63)
BRICK = RGBColor(0xD5, 0x5E, 0x00); NAVY = RGBColor(0x00, 0x72, 0xB2)
GREEN = RGBColor(0x00, 0x9E, 0x73); OCHRE = RGBColor(0xE6, 0x9F, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF); INK = RGBColor(0x1A, 0x1A, 0x1A); GREY = RGBColor(0x8A, 0x92, 0x9B)

STAGES = [
    ("1", "PROBLEM", BRICK, "Petiole length tracks etiolation —\nbut it is occluded and depth fails",
     "depth sensor dies on thin organs", None),
    ("2", "METHOD", NAVY, "Robot multi-view, depth-free;\npick the view that minimizes Var[L]",
     "Var[L] objective, not coverage", "ga_method.png"),
    ("3", "RESULT", GREEN, "Matches caliper across 20 plants;\nuncertainty views beat coverage-NBV",
     "MAE 4.1 mm   ·   r = 0.99", "ga_result.png"),
    ("4", "APPLICATION", OCHRE, "Etiolation readout, fully autonomous\n(no clicks, manual parity)",
     "AUC 0.98   ·   auto 5.7 mm", "ga_etiol.png"),
]


def _ea(r, latin="Times New Roman"):
    r.font.name = latin
    rPr = r._r.get_or_add_rPr(); ea = rPr.find(qn('a:ea'))
    if ea is None:
        ea = rPr.makeelement(qn('a:ea'), {}); rPr.append(ea)
    ea.set('typeface', "맑은 고딕")


def _tb(s, x, y, w, h, anchor=MSO_ANCHOR.MIDDLE):
    b = s.shapes.add_textbox(x, y, w, h); tf = b.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.04); tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02); tf.margin_bottom = Inches(0.02)
    return tf


def _run(p, t, size, bold=False, color=INK, align=PP_ALIGN.CENTER):
    p.alignment = align
    r = p.add_run(); r.text = t; r.font.size = Pt(size); r.font.bold = bold
    r.font.color.rgb = color; _ea(r); return r


def _rect(s, x, y, w, h, color, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, rad=0.08):
    shp = s.shapes.add_shape(shape, x, y, w, h)
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line; shp.line.width = Pt(1.2)
    shp.shadow.inherit = False
    try:
        shp.adjustments[0] = rad
    except Exception:
        pass
    return shp


def _img_fit(s, path, x, y, w, h):
    iw, ih = Image.open(path).size; ar = iw / ih
    W, H = int(w), int(h)
    if ar > W / H:
        dw = W; dh = int(W / ar)
    else:
        dh = H; dw = int(H * ar)
    s.shapes.add_picture(str(path), int(x) + (W - dw) // 2, int(y) + (H - dh) // 2, dw, dh)


def build():
    prs = Presentation(); prs.slide_width = Inches(13.33); prs.slide_height = Inches(5.33)
    SW = prs.slide_width
    s = prs.slides.add_slide(prs.slide_layouts[6])

    # title band
    _rect(s, 0, 0, SW, Inches(0.86), NAVY_D, shape=MSO_SHAPE.RECTANGLE)
    tf = _tb(s, Inches(0.3), 0, Inches(12.7), Inches(0.86))
    _run(tf.paragraphs[0], "Depth-free active-viewpoint measurement of strawberry petiole length",
         21, True, WHITE)

    m = Inches(0.22); gap = Inches(0.16)
    w = int((SW - 2 * m - 3 * gap) / 4)
    head_y, head_h = Inches(1.02), Inches(0.62)
    sub_y, sub_h = Inches(1.70), Inches(0.62)
    body_y, body_h = Inches(2.36), Inches(2.10)
    foot_y, foot_h = Inches(4.54), Inches(0.52)

    for i, (num, name, col, sub, foot, chart) in enumerate(STAGES):
        x = int(m) + i * (w + int(gap))
        # header strip + number badge
        _rect(s, x, int(head_y), w, int(head_h), col)
        badge = s.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.16), int(head_y) + Inches(0.15),
                                   Inches(0.32), Inches(0.32))
        badge.fill.solid(); badge.fill.fore_color.rgb = WHITE; badge.line.fill.background(); badge.shadow.inherit = False
        bt = badge.text_frame; bt.word_wrap = False
        _run(bt.paragraphs[0], num, 14, True, col)
        tf = _tb(s, x + Inches(0.54), int(head_y), w - Inches(0.6), int(head_h))
        _run(tf.paragraphs[0], name, 17, True, WHITE, PP_ALIGN.LEFT)
        # subtitle
        tf = _tb(s, x, int(sub_y), w, int(sub_h), MSO_ANCHOR.TOP)
        for j, ln in enumerate(sub.split("\n")):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            _run(p, ln, 12.5, False, INK)
        # body panel
        _rect(s, x, int(body_y), w, int(body_h), RGBColor(0xF6, 0xF7, 0xF9),
              line=RGBColor(0xE2, 0xE5, 0xE9), rad=0.04)
        if chart is None:
            ph = _rect(s, x + Inches(0.18), int(body_y) + Inches(0.18), w - Inches(0.36),
                       int(body_h) - Inches(0.36), RGBColor(0xEC, 0xEE, 0xF1),
                       line=col, rad=0.04)
            ptf = ph.text_frame; ptf.word_wrap = True
            _run(ptf.paragraphs[0], "📷", 22, False, col)
            p2 = ptf.add_paragraph(); _run(p2, "insert occluded-\npetiole photo", 12.5, True, col)
        else:
            _img_fit(s, ABL / chart, x + Inches(0.1), int(body_y) + Inches(0.1),
                     w - Inches(0.2), int(body_h) - Inches(0.2))
        # footer pill
        fp = _rect(s, x + Inches(0.18), int(foot_y), w - Inches(0.36), int(foot_h),
                   col, rad=0.5)
        ftf = fp.text_frame; ftf.word_wrap = True
        _run(ftf.paragraphs[0], foot, 12.5, True, WHITE)
        # arrow chevron
        if i < 3:
            ar = s.shapes.add_shape(MSO_SHAPE.CHEVRON, x + w + Inches(0.01),
                                    int(body_y) + int(body_h / 2) - Inches(0.16),
                                    int(gap) - Inches(0.02), Inches(0.32))
            ar.fill.solid(); ar.fill.fore_color.rgb = GREY; ar.line.fill.background(); ar.shadow.inherit = False

    prs.save(str(OUT))
    print("saved", OUT)


if __name__ == "__main__":
    build()
