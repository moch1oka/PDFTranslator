"""Generate the test PDFs listed in docs/02_pdf_changes.md §15.

PIL is used only to *draw* hardsub test images; all real text is PyMuPDF vector text with
Times New Roman. Run:  python tests/gen_test_pdfs.py [out_dir]
"""
from __future__ import annotations

import io
import os
import os.path as osp
import sys

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

HERE = osp.dirname(osp.abspath(__file__))
OUT = osp.join(HERE, 'data')
WIN_FONTS = osp.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts')
TNR = osp.join(WIN_FONTS, 'times.ttf')
if not osp.exists(TNR):
    for cand in ('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',
                 '/usr/share/fonts/truetype/croscore/Tinos-Regular.ttf'):
        if osp.exists(cand):
            TNR = cand
            break

A4 = (595, 842)
PARA = ('The quick brown fox jumps over the lazy dog near the river bank. '
        'Every morning the old fisherman checks his nets and counts the fish.')


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def hardsub_image(w: int, h: int, lines, font_px: int = 36, bg=(236, 226, 205), fg=(30, 30, 30), start=(40, 40), gap=1.3):
    img = Image.new('RGB', (w, h), bg)
    d = ImageDraw.Draw(img)
    for x in range(0, w, 60):  # some texture so inpainting has something to do
        d.line([(x, 0), (x + h // 3, h)], fill=(bg[0] - 12, bg[1] - 12, bg[2] - 12), width=3)
    font = ImageFont.truetype(TNR, font_px)
    x, y = start
    boxes = []
    for ln in lines:
        d.text((x, y), ln, font=font, fill=fg)
        bb = d.textbbox((x, y), ln, font=font)
        boxes.append(bb)
        y += int(font_px * gap)
    return img, boxes


def new_doc():
    doc = fitz.open()
    return doc


def add_text(page, rect, text, size=12, align=0, font='tnr', color=(0, 0, 0), render_mode=0):
    page.insert_font(fontname=font, fontfile=TNR)
    rc = page.insert_textbox(fitz.Rect(rect), text, fontname=font, fontsize=size, align=align, color=color,
                             render_mode=render_mode, lineheight=1.15)
    if rc < 0:
        raise RuntimeError(f'text does not fit in {rect}: {rc}')


def t1_hardsub_plain(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    img, _ = hardsub_image(1600, 2000, ['Chapter One', 'A storm was coming', 'over the quiet town.'], font_px=72, start=(120, 140))
    page.insert_image(fitz.Rect(40, 60, 555, 704), stream=_png(img))
    doc.save(path)


def t2_hardsub_hidden(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    lines = ['Chapter Two', 'The bridge was closed', 'for the whole winter.']
    W, H = 1600, 2000
    img, boxes = hardsub_image(W, H, lines, font_px=72, start=(120, 140))
    r = fitz.Rect(40, 60, 555, 704)
    page.insert_image(r, stream=_png(img))
    page.insert_font(fontname='tnr', fontfile=TNR)
    sx, sy = r.width / W, r.height / H
    for ln, bb in zip(lines, boxes):
        size = (bb[3] - bb[1]) * sy * 1.05
        page.insert_text((r.x0 + bb[0] * sx, r.y0 + bb[3] * sy), ln, fontname='tnr', fontsize=size, render_mode=3)
    doc.save(path)


def t3_softsub_bigimage(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    img = Image.new('RGB', (1190, 1684), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([100, 1000, 1090, 1600], fill=(200, 220, 240))  # a "picture" area in the lower half
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=_png(img))
    add_text(page, (60, 60, 535, 140), 'Introduction', size=20, align=1)
    add_text(page, (60, 160, 535, 300), PARA + ' ' + PARA, size=12, align=0)
    add_text(page, (60, 320, 535, 420), PARA, size=12, align=3)
    doc.save(path)


def t4_multi_images(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    for i, (x, y) in enumerate([(60, 80), (320, 80), (60, 420)]):
        img, _ = hardsub_image(860, 600, [f'Figure {i + 1}', 'label inside'], font_px=60, start=(60, 60))
        page.insert_image(fitz.Rect(x, y, x + 215, y + 150), stream=_png(img))
        add_text(page, (x, y + 155, x + 215, y + 185), f'Caption {i + 1}: small picture.', size=10, align=1)
    add_text(page, (320, 260, 535, 600), PARA + ' ' + PARA + ' ' + PARA, size=11, align=0)
    doc.save(path)


def t5_vertical(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    page.insert_font(fontname='tnr', fontfile=TNR)
    page.insert_text((300, 100), 'VERTICAL TITLE', fontname='tnr', fontsize=18, rotate=270)
    add_text(page, (60, 100, 260, 300), PARA, size=12)
    doc.save(path)


def t6_align(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    for i, al in enumerate((0, 1, 2, 3)):
        add_text(page, (60, 60 + i * 140, 400, 180 + i * 140), PARA, size=12, align=al)
    add_text(page, (420, 60, 560, 80), 'One line', size=12)
    doc.save(path)


def t7_fit(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    add_text(page, (60, 60, 300, 100), 'Short box that will get a long translation.', size=12)
    add_text(page, (60, 110, 300, 170), PARA, size=12)
    add_text(page, (320, 60, 535, 100), 'Right column box.', size=12)
    add_text(page, (60, 760, 535, 800), 'Footer near the bottom of the page.', size=12)
    doc.save(path)


def t8_shared_xref(path):
    doc = new_doc(); page = doc.new_page(width=A4[0], height=A4[1])
    img, _ = hardsub_image(800, 400, ['Shared logo'], font_px=80, start=(60, 120))
    stream = _png(img)
    xref = page.insert_image(fitz.Rect(60, 60, 260, 160), stream=stream)
    page.insert_image(fitz.Rect(300, 60, 500, 160), xref=xref)
    page2 = doc.new_page(width=A4[0], height=A4[1])
    page2.insert_image(fitz.Rect(60, 60, 260, 160), xref=xref)
    doc.save(path)


def t9_rotated(path):
    """Page content written upright in unrotated space, then /Rotate 90 (as scanners and
    'rotate page' tools do). Page 2 is /Rotate 270 with a hardsub image."""
    doc = new_doc()
    page = doc.new_page(width=A4[0], height=A4[1])
    add_text(page, (60, 60, 535, 100), 'Rotated page heading', size=18, align=1)
    add_text(page, (60, 120, 535, 260), PARA, size=12, align=0)
    img, _ = hardsub_image(1000, 500, ['Sign on the wall'], font_px=80, start=(80, 180))
    page.insert_image(fitz.Rect(60, 300, 460, 500), stream=_png(img))
    page.set_rotation(90)
    page2 = doc.new_page(width=A4[0], height=A4[1])
    img2, _ = hardsub_image(1000, 500, ['Second page sign'], font_px=80, start=(80, 180))
    page2.insert_image(fitz.Rect(60, 100, 460, 300), stream=_png(img2))
    add_text(page2, (60, 330, 535, 380), 'Text under the picture.', size=14)
    page2.set_rotation(270)
    doc.save(path)


def t10_rotated_upright(path):
    """The common real-world case: /Rotate 90 with the content drawn sideways so the page
    *displays* upright (landscape scan / 'rotate view'). In unrotated space the lines run
    vertically (dir (0, -1)). Layout is written in displayed coordinates and derotated."""
    doc = new_doc()
    page = doc.new_page(width=A4[0], height=A4[1])
    page.set_rotation(90)
    m = page.derotation_matrix

    def U(r):
        return (fitz.Rect(r) * m).normalize()
    page.insert_font(fontname='tnr', fontfile=TNR)
    for rect, text, size, al in (((60, 40, 780, 80), 'Upright heading on a rotated page', 18, 1),
                                 ((60, 90, 500, 260), PARA, 12, 0)):
        if page.insert_textbox(U(rect), text, fontname='tnr', fontsize=size, align=al, rotate=90, lineheight=1.15) < 0:
            raise RuntimeError('t10 text does not fit')
    img, _ = hardsub_image(1000, 500, ['Upright sign'], font_px=80, start=(80, 180))
    page.insert_image(U((520, 100, 800, 240)), stream=_png(img), rotate=90)
    doc.save(path)


ALL = {
    't1_hardsub_plain.pdf': t1_hardsub_plain,
    't2_hardsub_hidden.pdf': t2_hardsub_hidden,
    't3_softsub_bigimage.pdf': t3_softsub_bigimage,
    't4_multi_images.pdf': t4_multi_images,
    't5_vertical.pdf': t5_vertical,
    't6_align.pdf': t6_align,
    't7_fit.pdf': t7_fit,
    't8_shared_xref.pdf': t8_shared_xref,
    't9_rotated.pdf': t9_rotated,
    't10_rotated_upright.pdf': t10_rotated_upright,
}


def main(out_dir: str = OUT) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in ALL.items():
        p = osp.join(out_dir, name)
        fn(p)
        print('wrote', p)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
