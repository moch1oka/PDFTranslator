"""Live preview of the translated page, composed on the canvas instead of rendering a PDF:
page raster (cache JPG) -> inpainted images on their placements -> original text of
translated PDF-text boxes covered -> enlarged speech bubbles -> translations, laid out by the
same code as the PDF renderer (textfit.layout) and drawn as glyph runs of the same font
files at the same positions. Optional mask overlay. Rebuilt whenever the page's JSON changes
(pipeline step, edit, undo), so a translation shows up right away.

Layers (z): page -10, images -9, masks -8, translation -7, box borders 0.
"""
from __future__ import annotations

import os.path as osp
from typing import Dict, List, Optional, Tuple

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QBrush, QColor, QFont, QGlyphRun, QImage, QPainter, QPen, QPixmap, QRawFont, QTransform
from qtpy.QtWidgets import QGraphicsItem, QGraphicsPixmapItem

from pdftranslator.utils.logger import logger as LOGGER

Z_IMAGES, Z_MASKS, Z_TEXT = -9, -8, -7


class _RawFonts:
    _fonts: Dict[Tuple[str, float], QRawFont] = {}

    @classmethod
    def get(cls, path: str, size: float) -> QRawFont:
        key = (path, round(float(size), 3))
        f = cls._fonts.get(key)
        if f is None:
            f = QRawFont(path, float(size), QFont.HintingPreference.PreferNoHinting)
            if len(cls._fonts) > 256:
                cls._fonts.clear()
            cls._fonts[key] = f
        return f


class TranslationLayer(QGraphicsItem):
    """All translated boxes of a page in one item (draw ops prepared in :meth:`rebuild`)."""

    def __init__(self):
        super().__init__()
        self.setZValue(Z_TEXT)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.ops: List[tuple] = []
        self.rect = QRectF(0, 0, 1, 1)

    def boundingRect(self) -> QRectF:
        return self.rect

    def paint(self, p: QPainter, option, widget=None) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for op in self.ops:
            kind = op[0]
            if kind == 'fill':
                _, r, color = op
                p.fillRect(r, color)
            elif kind == 'bubble':
                _, r, fill, stroke, w, rx, ry = op
                p.setPen(QPen(stroke, w))
                p.setBrush(QBrush(fill))
                p.drawRoundedRect(r, rx, ry)
            elif kind == 'glyphs':
                _, tr, pos, run, color = op
                p.save()
                if tr is not None:
                    p.setTransform(tr, True)
                p.setPen(QPen(color))
                p.drawGlyphRun(pos, run)
                p.restore()
            elif kind == 'line':
                _, tr, a, b, color, w = op
                p.save()
                if tr is not None:
                    p.setTransform(tr, True)
                p.setPen(QPen(color, w))
                p.drawLine(a, b)
                p.restore()


def _glyph_run(text: str, font_path: str, size: float) -> Optional[QGlyphRun]:
    from pdftranslator.textfit.metrics import FontCache
    raw = _RawFonts.get(font_path, size)
    if not raw.isValid():
        return None
    idx = raw.glyphIndexesForString(text)
    if len(idx) != len(text):   # surrogates etc.: Qt's own advances
        adv = raw.advancesForGlyphIndexes(idx)
        xs = np.cumsum([0.0] + [a.x() for a in adv[:-1]]) if idx else []
    else:   # MuPDF's advances: the same as the PDF renderer
        f = FontCache.get(font_path)
        xs = np.cumsum([0.0] + [f.text_length(ch, fontsize=size) for ch in text[:-1]])
    gr = QGlyphRun()
    gr.setRawFont(raw)
    gr.setGlyphIndexes(idx)
    gr.setPositions([QPointF(float(x), 0.0) for x in xs])
    return gr


def _bg_color(img: Optional[QImage], r, scale: float) -> QColor:
    """Paper colour around a line box: median of a ring of pixels just outside it."""
    if img is None or img.isNull():
        return QColor(255, 255, 255)
    x0, y0, x1, y1 = [int(round(v * scale)) for v in r]
    W, H = img.width(), img.height()
    pts = []
    for x in range(max(0, x0 - 2), min(W, x1 + 3), max(1, (x1 - x0) // 24 or 1)):
        for y in (y0 - 2, y1 + 2):
            if 0 <= y < H:
                pts.append(img.pixel(x, y))
    for y in range(max(0, y0), min(H, y1), max(1, (y1 - y0) // 6 or 1)):
        for x in (x0 - 2, x1 + 2):
            if 0 <= x < W:
                pts.append(img.pixel(x, y))
    if not pts:
        return QColor(255, 255, 255)
    rgb = np.array([[(v >> 16) & 255, (v >> 8) & 255, v & 255] for v in pts])
    m = np.median(rgb, axis=0)
    return QColor(int(m[0]), int(m[1]), int(m[2]))


class PageLayers:
    def __init__(self, canvas):
        self.canvas = canvas
        self.text = TranslationLayer()
        canvas.addItem(self.text)
        self.images: List[QGraphicsPixmapItem] = []
        self.masks: List[QGraphicsPixmapItem] = []
        self.show_text = True
        self.show_inpaint = True
        self.show_mask = False

    def clear(self) -> None:
        for it in self.images + self.masks:
            self.canvas.removeItem(it)
        self.images, self.masks = [], []
        self.text.prepareGeometryChange()
        self.text.ops = []
        self.text.update()

    def set_visible(self, text: Optional[bool] = None, inpaint: Optional[bool] = None,
                    mask: Optional[bool] = None) -> None:
        if text is not None:
            self.show_text = text
        if inpaint is not None:
            self.show_inpaint = inpaint
        if mask is not None:
            self.show_mask = mask
        self.text.setVisible(self.show_text)
        for it in self.images:
            it.setVisible(self.show_inpaint)
        for it in self.masks:
            it.setVisible(self.show_mask)

    # ---- build ---------------------------------------------------------------------
    def rebuild(self, proj, i: int, page_img: Optional[QImage], dpi: float, default_font_path: str = '') -> None:
        self.clear()
        if proj is None or proj.is_empty():
            return
        page = proj.page(i)
        w, h = page.size_pt
        self.text.rect = QRectF(0, 0, w, h)
        work = proj.paths['work']
        for im in page.images:
            self._add_image(proj, i, im, work)
        try:
            self.text.ops = self._text_ops(page, page_img, dpi, default_font_path)
        except Exception:
            LOGGER.exception('preview layout failed')
            self.text.ops = []
        self.set_visible()
        self.text.update()

    def _place(self, item: QGraphicsPixmapItem, im: Dict, pw: int, ph: int) -> None:
        moved = im.get('moved_to')
        tr = im.get('transform')
        if not moved and tr and len(tr) == 6 and pw and ph:
            a, b, c, d, e, f = (float(v) for v in tr)
            item.setTransform(QTransform(a / pw, b / pw, c / ph, d / ph, e, f))
        else:
            r = moved or im['bbox']
            item.setTransform(QTransform((r[2] - r[0]) / pw, 0, 0, (r[3] - r[1]) / ph, r[0], r[1]))

    def _add_image(self, proj, i: int, im: Dict, work: str) -> None:
        rel = im.get('inpainted')
        path = osp.join(work, rel) if rel else ''
        if path and osp.exists(path):
            pm = QPixmap(path)
            if not pm.isNull():
                it = QGraphicsPixmapItem(pm)
                it.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
                it.setZValue(Z_IMAGES)
                it.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._place(it, im, pm.width(), pm.height())
                self.canvas.addItem(it)
                self.images.append(it)
        try:
            m = proj.load_mask(i, int(im['xref']), int(im.get('occurrence', 0)))
        except Exception:
            m = None
        if m is not None and m.size:
            rgba = np.zeros((m.shape[0], m.shape[1], 4), np.uint8)
            rgba[..., 0] = 255
            rgba[..., 3] = (m > 0).astype(np.uint8) * 110
            qi = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
            it = QGraphicsPixmapItem(QPixmap.fromImage(qi))
            it.setZValue(Z_MASKS)
            it.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._place(it, im, qi.width(), qi.height())
            self.canvas.addItem(it)
            self.masks.append(it)

    def _text_ops(self, page, page_img: Optional[QImage], dpi: float, default_font_path: str) -> List[tuple]:
        from pdftranslator.pdf.rotation import point_from_frame, to_frame
        from pdftranslator.textfit.fit import layout_for_block
        ops: List[tuple] = []
        W, H = page.size_pt
        scale = dpi / 72.0
        live = [b for b in page.blocks if b.translation.strip() and not b.keeps_original]
        # 1. original text of translated PDF-text boxes: covered with the paper colour (the
        #    renderer removes those glyphs; image text is already gone from the inpainted copy)
        for b in live:
            if b.source != 'pdf_text':
                continue   # hidden OCR text is invisible; a scan's text goes with the inpainted image
            for r in ([ln.bbox for ln in b.lines] or [b.orig_xyxy or b.xyxy]):
                ops.append(('fill', QRectF(r[0], r[1], r[2] - r[0], r[3] - r[1]), _bg_color(page_img, r, scale)))
        # 2. larger speech bubbles
        for b in live:
            d = (b.bubble or {}).get('draw')
            if not d:
                continue
            rad = b.bubble.get('radius') or [0, 0]
            st = b.bubble.get('stroke') or (0, 0, 0)
            fi = b.bubble.get('fill') or (255, 255, 255)
            ops.append(('bubble', QRectF(d[0], d[1], d[2] - d[0], d[3] - d[1]), QColor(*fi), QColor(*st),
                        float(b.bubble.get('stroke_w') or 1.0), float(rad[0] or 0), float(rad[1] or 0)))
        # 3. translations
        for b in live:
            a = b.angle
            fbox = to_frame(b.xyxy, W, H, a)
            res = layout_for_block(b, default_font_path, box=fbox)
            base = QColor(*[int(c) for c in b.color])
            tr = None
            dx = dy = 0.0
            if a:
                px, py = point_from_frame(fbox[0], fbox[1], W, H, a)
                import math
                c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
                tr = QTransform.fromTranslate(-px, -py) * QTransform(c, s, -s, c, 0, 0) * QTransform.fromTranslate(px, py)
                dx, dy = px - fbox[0], py - fbox[1]
            for run in res.runs:
                if not run.text or not run.text.strip():
                    continue
                st = run.style
                rgb = st.rgb() if st is not None else None
                color = QColor(*rgb) if rgb else base
                size = run.size or res.size
                gr = _glyph_run(run.text, run.font_path or res.font_path, size)
                if gr is not None:
                    ops.append(('glyphs', tr, QPointF(run.x + dx, run.y + dy), gr, color))
                if st is not None and (st.underline or st.strike):
                    lw = max(0.4, 0.05 * size)
                    for on, off in ((st.underline, 0.17 * size), (st.strike, -0.26 * size)):
                        if on:
                            y = run.y + dy + off
                            ops.append(('line', tr, QPointF(run.x + dx, y), QPointF(run.x + dx + run.width, y), color, lw))
        return ops
