"""Inpainter base (BT ``modules/inpaint/base.py``).

Kept: ``_inpaint(img RGB uint8, mask HxW uint8, rects) -> RGB``, crop-by-block with an
enlarged window (ratio 1.7), alpha preserved, pixels outside the mask untouched.
New (spec 2.3): ``inpaint_page`` runs per embedded image at native resolution for blocks
whose ``source`` is ``image`` or ``pdf_hidden``; ``pdf_text`` blocks are erased by
redaction at render time, not here.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np

from pdftranslator.pdf import geometry
from pdftranslator.pdf.rotation import angle_from_vector
from pdftranslator.utils.registry import Registry
from pdftranslator.utils.textblock import PdfTextBlock

from ..base import BaseModule, LOGGER
from ..exceptions import ModuleRunError

INPAINTERS = Registry('inpainters')


def register_inpainter(name: str):
    def deco(cls):
        cls._registry_key = name
        INPAINTERS.register_module(name)(cls)
        return cls
    return deco


def enlarge_window(rect, im_w, im_h, ratio=1.7, aspect_ratio=1.0) -> List[int]:
    """Port of BT ``imgproc_utils.enlarge_window`` (simplified: grow area by ``ratio``)."""
    x0, y0, x1, y1 = [float(v) for v in rect]
    w, h = x1 - x0, y1 - y0
    s = np.sqrt(ratio)
    pad_w, pad_h = (s - 1) * w / 2 + h * 0.5, (s - 1) * h / 2 + h * 0.5
    return [int(max(0, x0 - pad_w)), int(max(0, y0 - pad_h)), int(min(im_w, x1 + pad_w)), int(min(im_h, y1 + pad_h))]


def text_mask_in_rects(img: np.ndarray, rects: Sequence[Sequence[float]], dilate: int = 2) -> np.ndarray:
    """Glyph mask inside line rectangles (Otsu, text = minority class)."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    mask = np.zeros((h, w), np.uint8)
    for r in rects:
        x0, y0, x1, y1 = int(max(0, r[0])), int(max(0, r[1])), int(min(w, np.ceil(r[2]))), int(min(h, np.ceil(r[3])))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        crop = gray[y0:y1, x0:x1]
        _, t = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if cv2.countNonZero(t) > t.size / 2:
            t = 255 - t
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], t)
    if dilate > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return mask


def glyph_color(img: np.ndarray, rects) -> Optional[List[int]]:
    """Median colour of the glyph pixels (Otsu minority class, eroded off the anti-aliased
    edge) inside ``rects`` of ``img`` (RGB). None when there is no clear text.

    >>> im = np.full((20, 60, 3), (20, 40, 120), np.uint8); im[6:14, 5:55] = (250, 220, 30)
    >>> glyph_color(im, [[0, 0, 60, 20]])
    [250, 220, 30]

    Thin dark strokes with grey anti-aliased edges give the dark ink, not the grey:

    >>> im = np.full((20, 60, 3), 255, np.uint8)
    >>> for x in range(5, 55, 4): im[5:15, x] = 20; im[5:15, x + 1] = 150
    >>> glyph_color(im, [[0, 0, 60, 20]])
    [20, 20, 20]
    """
    m = text_mask_in_rects(img, rects, dilate=0)
    if not m.any():
        return None
    core = cv2.erode(m, np.ones((3, 3), np.uint8))
    if cv2.countNonZero(core) >= 20:
        m = core
    region = np.zeros_like(m)
    for r in rects:
        region[max(0, int(r[1])):int(np.ceil(r[3])), max(0, int(r[0])):int(np.ceil(r[2]))] = 1
    fg = img[..., :3][m > 0].astype(np.float32)
    bg = img[..., :3][(region > 0) & (m == 0)].astype(np.float32)
    if len(fg) < 10 or len(bg) < 10:
        return None
    c, b = np.median(fg, axis=0), np.median(bg, axis=0)
    if np.abs(c - b).max() < 40:  # no readable contrast: leave the colour alone
        return None
    # thin strokes of small labels are mostly anti-aliased edge: their median is grey (140
    # for black 5 pt labels). The quarter of glyph pixels farthest from the background is
    # the ink itself.
    lum = fg @ np.array([0.299, 0.587, 0.114], np.float32)
    lb = float(b @ np.array([0.299, 0.587, 0.114], np.float32))
    far = fg[lum <= np.percentile(lum, 25)] if float(np.median(lum)) < lb else fg[lum >= np.percentile(lum, 75)]
    if len(far) >= 5:
        c = np.median(far, axis=0)
    return [int(round(v)) for v in c]


def set_block_colors_from_image(proj, page_idx: int, blocks: List[PdfTextBlock]) -> None:
    """Text colour of ``image`` / ``pdf_hidden`` blocks from the pixels they sit on (their own
    colour is unknown or that of an invisible OCR layer)."""
    page = proj.page(page_idx)
    by_img = {}
    for b in blocks:
        if b.source in ('image', 'pdf_hidden') and b.image_ref:
            by_img.setdefault((int(b.image_ref['xref']), int(b.image_ref.get('occurrence', 0))), []).append(b)
    for im in page.images:
        key = (int(im['xref']), int(im.get('occurrence', 0)))
        if key not in by_img:
            continue
        try:
            img = proj.doc.extract_image(key[0])
        except Exception as e:  # colour is cosmetic: never fail detection for it
            LOGGER.warning(f'page {page_idx}: cannot read image {key[0]} for text colour: {e}')
            continue
        if img is None:
            continue
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        size = (img.shape[1], img.shape[0])
        for b in by_img[key]:
            rects = [geometry.pt_rect_to_img_px(im['transform'], size, ln.bbox) for ln in (b.lines or [])] \
                or [geometry.pt_rect_to_img_px(im['transform'], size, b.xyxy)]
            c = glyph_color(img, rects)
            if c is not None:
                b.color = c


def _rgb(img: np.ndarray) -> np.ndarray:
    return np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else np.ascontiguousarray(img[..., :3])


def _bubble_px(img: np.ndarray, tr, size, b: PdfTextBlock) -> Optional[dict]:
    from pdftranslator.utils.imgproc_utils import find_bubble
    br = geometry.pt_rect_to_img_px(tr, size, b.orig_xyxy or b.xyxy)
    hs = sorted(r[3] - r[1] for r in ([geometry.pt_rect_to_img_px(tr, size, ln.bbox) for ln in b.lines] or [br]))
    lh = max(4, hs[len(hs) // 2])
    found = find_bubble(img, br, lh)
    if found is None and br[2] - br[0] > 4 * lh:
        # the OCR box reaches over the outline (its "(" and "~" are the outline): its inner part
        found = find_bubble(img, [br[0] + int(0.6 * lh), br[1], br[2] - int(0.6 * lh), br[3]], lh)
    return found


def mark_bubbles(proj, page_idx: int) -> int:
    """Find the closed speech bubble around each horizontal raster text block of the page
    (``blk.bubble``, page pt) and give the text of the page's bubbles one font size: the
    hidden OCR layer and the raster detector estimate the same lettering a few pt apart
    (13.3 / 11.6 / 15.9), which shows once translated. Returns the number of bubbles."""
    page = proj.page(page_idx)
    found = []
    try:
        turned = int(proj.doc.page(page_idx).rotation or 0)
    except Exception:
        turned = 0
    for im in page.images if not turned else []:
        xref, occ = int(im['xref']), int(im.get('occurrence', 0))
        blks = [b for b in page.blocks if b.source in ('image', 'pdf_hidden') and b.image_ref
                and b.image_ref.get('xref') == xref and b.image_ref.get('occurrence', 0) == occ
                and b.has_text() and b.angle == 0 and b.direction == 'h']
        tr = im['transform']
        if not blks or angle_from_vector(tr[0], tr[1]) % 360 != 0:
            for b in blks:
                b.bubble = None
            continue
        try:
            img = _rgb(proj.doc.extract_image(xref))
        except Exception as e:   # cosmetic: never fail the page for it
            LOGGER.warning(f'page {page_idx}: cannot read image {xref} for bubbles: {e}')
            continue
        size = (img.shape[1], img.shape[0])
        for b in blks:
            d = _bubble_px(img, tr, size, b)
            if d is None:
                b.bubble = None
                continue
            box = geometry.img_rect_to_pt(tr, size, d['box'])
            k = (box[2] - box[0]) / max(1, d['box'][2] - d['box'][0])   # pt per px
            rad = [round(v * k, 2) for v in d['radius']]
            b.bubble = {'box': [round(v, 2) for v in box],
                        'rects': [[round(v, 2) for v in geometry.img_rect_to_pt(tr, size, r)] for r in d['rects']],
                        'fill': d['fill'], 'stroke': d['stroke'], 'stroke_w': round(d['stroke_w'] * k, 2),
                        'radius': rad,
                        # a speech bubble is rounded; a square frame may be a table cell
                        'round': min(rad) >= 0.15 * min(box[2] - box[0], box[3] - box[1])}
            if b.bubble['round']:
                found.append(b)
    found = _merge_bubble_blocks(page, found)
    free = [b for b in found if not b.locked and b.fit_state != 'manual']
    sizes = sorted(b.font_size for b in found if b.source == 'pdf_hidden') or sorted(b.font_size for b in found)
    if len(found) >= 2 and sizes:
        m = sizes[len(sizes) // 2]
        for b in free:
            if 0.75 * m <= b.font_size <= 1.35 * m:
                b.font_size = m
    return len(found)


def _merge_bubble_blocks(page, found: List[PdfTextBlock]) -> List[PdfTextBlock]:
    """Blocks of one bubble become one: a line the OCR layer lost was read from the pixels
    as a block of its own ("We have no record of a" / "reservation in your name."), and
    translated apart the halves neither read as one sentence nor fit the bubble together.
    Only before translation (a merge would drop a translation already made).

    >>> from types import SimpleNamespace
    >>> from pdftranslator.utils.textblock import LineInfo
    >>> bb = {'box': [0, 0, 100, 40]}
    >>> a = PdfTextBlock([5, 5, 90, 18], source='pdf_hidden', text=['We have no record of a'],
    ...                  lines=[LineInfo([5, 5, 90, 18])], bubble=dict(bb))
    >>> b = PdfTextBlock([5, 20, 95, 33], source='image', text=['reservation in your name.'],
    ...                  lines=[LineInfo([5, 20, 95, 33])], bubble=dict(bb))
    >>> pg = SimpleNamespace(blocks=[a, b])
    >>> [x.text for x in _merge_bubble_blocks(pg, [a, b])], len(pg.blocks), a.xyxy, a.source
    ([['We have no record of a', 'reservation in your name.']], 1, [5.0, 5.0, 95.0, 33.0], 'pdf_hidden')
    """
    groups: List[List[PdfTextBlock]] = []
    for b in found:
        g = next((g for g in groups if all(abs(u - v) <= 2.0 for u, v in zip(g[0].bubble['box'], b.bubble['box']))), None)
        if g is None:
            groups.append([b])
        else:
            g.append(b)
    out = []
    for g in groups:
        g.sort(key=lambda x: (x.y0, x.x0))
        if len(g) < 2 or any(x.locked or x.fit_state == 'manual' or x.translation.strip() or x.keeps_original
                             for x in g):
            out.extend(g)
            continue
        head = g[0]
        for x in g[1:]:
            head.lines = list(head.lines) + list(x.lines)
            head.text = list(head.text) + list(x.text)
            head.xyxy = [min(head.xyxy[0], x.xyxy[0]), min(head.xyxy[1], x.xyxy[1]),
                         max(head.xyxy[2], x.xyxy[2]), max(head.xyxy[3], x.xyxy[3])]
            o, p = head.orig_xyxy or head.xyxy, x.orig_xyxy or x.xyxy
            head.orig_xyxy = [min(o[0], p[0]), min(o[1], p[1]), max(o[2], p[2]), max(o[3], p[3])]
            if x.source == 'pdf_hidden':
                head.source = 'pdf_hidden'
            page.blocks.remove(x)
        out.append(head)
    return out


def bubble_outline_mask(img: np.ndarray, tr, size, blocks: List[PdfTextBlock]) -> np.ndarray:
    """Pixels of the outlines of the bubbles around ``blocks``: never erased (a mask grown
    to whole lines reached the outline of a bubble that hugs its text)."""
    out = np.zeros(img.shape[:2], np.uint8)
    for b in blocks:
        if not b.bubble:
            continue
        d = _bubble_px(img, tr, size, b)
        if d is None:
            continue
        inner = d['interior']
        w = int(d['stroke_w']) + 3
        ring = (cv2.dilate(inner, np.ones((2 * w + 1, 2 * w + 1), np.uint8)) > 0) & (inner == 0)
        x0, y0 = d['offset']
        sub = out[y0:y0 + ring.shape[0], x0:x0 + ring.shape[1]]
        sub[ring[:sub.shape[0], :sub.shape[1]]] = 255
    return out


def grow_mask_to_lines(det_mask: np.ndarray, region: np.ndarray, line_h: float, vertical: bool = False,
                       min_inside: float = 0.0) -> np.ndarray:
    """Detector-mask pixels whose *text line* touches ``region``.

    Glyphs are joined into line components by a closing along the line (kernel ~ line
    height), so a block box that covers only part of the drawn text (hidden text layer
    narrower than the hardsub, user-drawn box) still erases the whole line it overlaps.
    ``vertical``: the lines run along the image's y axis (sideways text in the pixels).
    ``min_inside``: keep only components with at least this share of their pixels inside
    ``region`` (a bullet or the line below grazing the region's edge is not part of it).

    >>> det = np.zeros((40, 100), np.uint8); det[5:15, 34:60] = 255; det[18:28, 40:50] = 255  # line, bullet below
    >>> reg = np.zeros_like(det); reg[4:20, 30:62] = 255  # the line's rect grazes the bullet's top 2 rows
    >>> int(grow_mask_to_lines(det, reg, 10).sum() // 255), int(grow_mask_to_lines(det, reg, 10, min_inside=0.3).sum() // 255)
    (360, 260)
    """
    k = max(3, int(round(line_h)))
    ksize = (max(1, k // 4), k) if vertical else (k, max(1, k // 4))
    joined = cv2.morphologyEx(det_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, ksize))
    joined = np.maximum(joined, det_mask)  # an even kernel shifts the closing by 1 px: keep every glyph pixel
    n, labels = cv2.connectedComponents((joined > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(det_mask)
    touched = np.unique(labels[(region > 0) & (joined > 0)])
    touched = touched[touched > 0]
    if min_inside > 0 and len(touched):
        tot = np.bincount(labels[joined > 0].ravel(), minlength=n)
        ins = np.bincount(labels[(joined > 0) & (region > 0)].ravel(), minlength=n)
        touched = np.array([t for t in touched if ins[t] >= min_inside * tot[t]], dtype=touched.dtype)
    keep = np.isin(labels, touched)
    return np.where(keep, det_mask, 0).astype(np.uint8)


def drop_dark_blobs(mask: np.ndarray, img: np.ndarray, region: np.ndarray, max_inside: float = 0.1,
                    dark_share: float = 0.6) -> np.ndarray:
    """Detector pixels grown to a line can reach a solid dark shape just before it - an
    exercise number badge ("137.3" white on navy, a few pixels from "Complete the
    sentences"), which the detector marks whole. Such a piece (almost none of it inside the
    lines being erased, mostly dark pixels under it) is no text of the line: dropped.

    >>> img = np.full((30, 120, 3), 250, np.uint8); img[5:25, 5:35] = 30     # the badge
    >>> img[10:20, 50:110:3] = 0                                             # the line's glyphs
    >>> m = np.zeros((30, 120), np.uint8); m[5:25, 5:35] = 255; m[8:22, 48:112] = 255
    >>> reg = np.zeros_like(m); reg[6:24, 45:115] = 255
    >>> out = drop_dark_blobs(m, img, reg); int(out[15, 20]), int(out[15, 60])
    (0, 255)
    """
    if img.ndim != 3 or not mask.any():
        return mask
    n, labels, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    gray = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2GRAY)
    out = mask.copy()
    for i in range(1, n):
        x, y, w, h, a = st[i]
        sub = labels[y:y + h, x:x + w] == i
        if (region[y:y + h, x:x + w][sub] > 0).mean() > max_inside:
            continue
        if (gray[y:y + h, x:x + w][sub] < 110).mean() >= dark_share:
            out[y:y + h, x:x + w][sub] = 0
    return out


def highlight_mask(img: np.ndarray, rects, vertical: bool = False) -> np.ndarray:
    """Colour patches behind erased lines (a word highlighted in light blue): pixels around a
    line rect clearly more saturated than its surroundings, where the surroundings are
    plain (white / grey paper). Left in place they float as empty boxes once the line is
    redrawn elsewhere. Coloured backgrounds (header bars, pictures) are left alone.

    >>> img = np.full((40, 100, 3), 250, np.uint8); img[12:28, 30:50] = (240, 225, 200)  # light blue box (RGB)
    >>> img[16:24, 33:47] = 20                                                            # the word on it
    >>> m = highlight_mask(img, [[25, 15, 80, 25]]); bool(m[13, 31]), bool(m[5, 31]), int(m[20, 70])
    (True, False, 0)

    A coloured badge just before the line reaches only into the margin around it:

    >>> img = np.full((40, 120, 3), 250, np.uint8); img[12:28, 5:38] = (40, 50, 120); img[16:24, 42:110] = 20
    >>> int(highlight_mask(img, [[40, 15, 112, 25]])[20, 36])
    0
    """
    h_, w_ = img.shape[:2]
    out = np.zeros((h_, w_), np.uint8)
    if img.ndim != 3 or not len(rects):
        return out
    hsv = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1].astype(np.int16), hsv[..., 2]
    for x0, y0, x1, y1 in rects:
        lh = (x1 - x0) if vertical else (y1 - y0)
        px, py = (0.5 * lh, 0.3 * lh) if vertical else (0.3 * lh, 0.5 * lh)
        e = [max(0, int(x0 - px)), max(0, int(y0 - py)), min(w_, int(np.ceil(x1 + px))), min(h_, int(np.ceil(y1 + py)))]
        if e[2] <= e[0] or e[3] <= e[1]:
            continue
        rw = max(2, int(0.3 * lh))
        o = [max(0, e[0] - rw), max(0, e[1] - rw), min(w_, e[2] + rw), min(h_, e[3] + rw)]
        ring = np.ones((o[3] - o[1], o[2] - o[0]), bool)
        ring[e[1] - o[1]:e[3] - o[1], e[0] - o[0]:e[2] - o[0]] = False
        rs = S[o[1]:o[3], o[0]:o[2]][ring]
        if rs.size < 8 or np.median(rs) > 12 or np.median(V[o[1]:o[3], o[0]:o[2]][ring]) < 170:
            continue  # not plain paper around the line
        sub = (S[e[1]:e[3], e[0]:e[2]] > max(22, int(np.median(rs)) + 15)) & (V[e[1]:e[3], e[0]:e[2]] > 120)
        # a highlight is a box: take its whole rectangle + a margin, or the soft unmasked edge
        # is all an inpainter needs to draw the box again
        n, _, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
        pad = max(2, int(round(0.12 * lh)))
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < max(6, 0.02 * lh * lh) or a < 0.3 * w * h:
                continue  # specks, or a thin coloured stroke (not a filled patch)
            gx0, gy0 = e[0] + x, e[1] + y
            if (min(gx0 + w, x1) - max(gx0, x0)) * (min(gy0 + h, y1) - max(gy0, y0)) < 0.5 * w * h \
                    or min(gx0 + w, x1) <= max(gx0, x0):
                continue  # in the margin around the line, not under it (a number badge beside it)
            X0, Y0 = max(0, e[0] + x - pad), max(0, e[1] + y - pad)
            out[Y0:min(h_, e[1] + y + h + pad), X0:min(w_, e[0] + x + w + pad)] = 255
    return out


def protect_rects(mask: np.ndarray, keep, erase) -> np.ndarray:
    """Clear ``mask`` inside ``keep`` rects, except where an ``erase`` rect (a line being
    replaced) covers the pixel too.

    >>> m = np.full((30, 10), 255, np.uint8)
    >>> int(protect_rects(m, [[0, 0, 10, 12]], [[0, 10, 10, 20]]).sum() // 255)
    200
    """
    if not keep:
        return mask
    prot = np.zeros(mask.shape[:2], bool)
    for x0, y0, x1, y1 in keep:
        prot[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    for x0, y0, x1, y1 in erase:
        prot[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    return np.where(prot, 0, mask).astype(mask.dtype)


def pad_rects(rects, fx: float = 0.5, fy: float = 0.15, im_w: int = 1 << 30, im_h: int = 1 << 30,
              vertical: bool = False):
    """Pad line rects by ``fx`` x line height along the line and ``fy`` across it."""
    out = []
    for r in rects:
        h = (r[2] - r[0]) if vertical else (r[3] - r[1])
        px, py = (fy * h, fx * h) if vertical else (fx * h, fy * h)
        out.append([max(0, int(r[0] - px)), max(0, int(r[1] - py)), min(im_w, int(np.ceil(r[2] + px))),
                    min(im_h, int(np.ceil(r[3] + py)))])
    return out


def match_fill_tone(out: np.ndarray, src: np.ndarray, mask: np.ndarray, max_shift: float = 12.0) -> np.ndarray:
    """Shift each filled region's colour so its edge matches the untouched pixels around it.

    Learned inpainters (AOT, LaMa) can fill a few levels darker/lighter than a flat
    background, which leaves faint "ghost" glyphs. Per connected mask region: offset =
    median(ring outside the mask in ``src``) - median(inner edge of the fill in ``out``),
    capped at ``max_shift`` so textured backgrounds are not repainted.

    >>> src = np.full((20, 40, 3), 200, np.uint8); m = np.zeros((20, 40), np.uint8); m[8:12, 10:30] = 255
    >>> out = src.copy(); out[m > 0] = 196
    >>> int(match_fill_tone(out, src, m)[10, 20, 0])
    200
    """
    if out.ndim != 3 or not mask.any():
        return out
    m = (mask > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(cv2.dilate(m, np.ones((3, 3), np.uint8)), connectivity=8)
    res = out.astype(np.float32)
    k5 = np.ones((5, 5), np.uint8)
    for i in range(1, n):
        comp = ((labels == i) & (m > 0)).astype(np.uint8)
        if comp.sum() < 4:
            continue
        ring = (cv2.dilate(comp, k5) > 0) & (m == 0)
        inner = (comp > 0) & (cv2.erode(comp, np.ones((3, 3), np.uint8)) == 0)
        if ring.sum() < 4 or inner.sum() < 4:
            continue
        shift = np.median(src[ring].astype(np.float32), axis=0) - np.median(res[inner], axis=0)
        res[comp > 0] += np.clip(shift, -max_shift, max_shift)
    return np.clip(np.round(res), 0, 255).astype(np.uint8)


def flat_fill(out: np.ndarray, src: np.ndarray, mask: np.ndarray, share: float = 0.9, tol: float = 22.0,
              near: int = 6) -> np.ndarray:
    """Masked regions on a flat background (paper) get the background colour itself.

    Learned inpainters asked to fill a label on a scanned page paint text-like ghosts
    ("Lateral circumflex" came back as grey scribbles). Per connected mask region: when at
    least ``share`` of the ring around it (in ``src``) is within ``tol`` of the ring's
    median, the region becomes that median, except within ``near`` px of strong ink on the
    ring (a leader line ending at the label): the inpainter continues that. A region on a
    photo (ring not flat) keeps the inpainter's fill.

    >>> src = np.full((30, 60, 3), 245, np.uint8); m = np.zeros((30, 60), np.uint8); m[10:20, 10:50] = 255
    >>> out = src.copy(); out[12:18, 15:45] = 120
    >>> int(flat_fill(out, src, m)[15, 30, 0])
    245
    >>> src[:, 30] = 0; [int(flat_fill(out, src, m)[15, x, 0]) for x in (20, 30)]   # a line crosses it
    [245, 120]
    """
    if out.ndim != 3 or not mask.any():
        return out
    m = (mask > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(m, connectivity=8)
    res = out.copy()
    k = np.ones((7, 7), np.uint8)
    for i in range(1, n):
        comp = (labels == i).astype(np.uint8)
        ring = (cv2.dilate(comp, k) > 0) & (m == 0)
        if ring.sum() < 12:
            continue
        px = src[ring][:, :3].astype(np.float32)
        med = np.median(px, axis=0)
        dev = np.abs(px - med).max(axis=1)
        # mostly within tol, and next to no strong ink (a drawn line, a leader) touching it
        if (dev <= tol).mean() < share:
            continue
        strong = np.zeros_like(comp)
        ys, xs = np.nonzero(ring)
        hit = dev > 3 * tol
        strong[ys[hit], xs[hit]] = 1
        keep = cv2.dilate(strong, np.ones((2 * near + 1, 2 * near + 1), np.uint8)) > 0
        res[(comp > 0) & ~keep, :3] = np.round(med).astype(np.uint8)
    return res


class InpainterBase(BaseModule):
    inpaint_by_block = True

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, rects: Optional[List[List[int]]] = None) -> np.ndarray:
        raise NotImplementedError

    def inpaint(self, img: np.ndarray, mask: np.ndarray, rects: Optional[List[List[int]]] = None) -> np.ndarray:
        if not self.all_model_loaded():
            self.load_model()
        alpha = None
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[..., 3:4]
            img = np.ascontiguousarray(img[..., :3])
        mask = (mask > 127).astype(np.uint8) * 255
        mask0 = mask.copy()
        try:
            if not self.inpaint_by_block or not rects:
                out = match_fill_tone(self._inpaint(img, mask, rects), img, mask)
            else:
                im_h, im_w = img.shape[:2]
                out = img.copy()
                for r in rects:
                    e = enlarge_window(r, im_w, im_h)
                    msk = mask[e[1]:e[3], e[0]:e[2]]
                    if not msk.any():
                        continue
                    crop = out[e[1]:e[3], e[0]:e[2]]
                    res = match_fill_tone(self._inpaint(np.ascontiguousarray(crop), np.ascontiguousarray(msk), None),
                                          crop, msk)
                    m3 = (msk > 0)[..., None]
                    out[e[1]:e[3], e[0]:e[2]] = np.where(m3, res, crop)
                    mask[e[1]:e[3], e[0]:e[2]] = 0  # BT: avoid inpainting the same pixels twice
        except ModuleRunError:
            raise
        except Exception as e:
            raise ModuleRunError(f'{self.name}: {e}') from e
        out = flat_fill(out, img, mask0)
        if alpha is not None:
            out = np.concatenate([out, alpha], axis=2)
        return out

    # ---- PDF page --------------------------------------------------------------
    def inpaint_page(self, proj, page_idx: int, stop_event=None) -> int:
        """Inpaint every embedded image of the page that carries ``image``/``pdf_hidden``
        blocks. Returns the number of images written."""
        page = proj.page(page_idx)
        written = 0
        for im in page.images:
            if stop_event is not None and stop_event.is_set():
                break
            xref, occ = int(im['xref']), int(im.get('occurrence', 0))
            blks = [b for b in page.blocks if b.source in ('image', 'pdf_hidden') and b.image_ref
                    and not b.keeps_original
                    # a detector box OCR found no text in (arrow, line art) has nothing to replace
                    and (b.has_text() or b.det_model == 'manual')
                    and b.image_ref.get('xref') == xref and b.image_ref.get('occurrence', 0) == occ]
            if not blks:
                im.pop('inpainted', None)  # an earlier run's copy would hide text now kept
                continue
            img = proj.doc.extract_image(xref)
            size = (img.shape[1], img.shape[0])
            tr = im['transform']
            # text direction relative to the pixels: sideways text (e.g. a scan stored
            # landscape on a /Rotate page) has its lines along the image's y axis
            img_ang = angle_from_vector(tr[0], tr[1])
            rels = [(b.angle - img_ang) % 180 for b in blks]
            vertical = rels.count(90) > len(rels) / 2
            line_rects = []    # raster / manual blocks: lines + their block box
            grow_rects = []
            hidden_rects = []  # hidden-layer lines, padded: they know where their text is
            hidden_hs = []     # their unpadded heights
            blk_rects = []
            for b in blks:
                br = geometry.pt_rect_to_img_px(tr, size, b.xyxy)
                blk_rects.append(br)
                rs = [geometry.pt_rect_to_img_px(tr, size, ln.bbox) for ln in (b.lines or [])] or [br]
                if b.source == 'pdf_hidden':  # hidden layer rarely matches the drawn glyphs exactly
                    hidden_hs.extend(((r[2] - r[0]) if vertical else (r[3] - r[1])) for r in rs)
                    hidden_rects.extend(pad_rects(rs, im_w=size[0], im_h=size[1], vertical=vertical))
                else:
                    line_rects.extend(rs)
                    grow_rects.extend(rs + [br])
            hs = sorted(((r[2] - r[0]) if vertical else (r[3] - r[1])) for r in line_rects + hidden_rects) or [10]
            line_h = hs[len(hs) // 2]
            det_mask = proj.load_mask(page_idx, xref, occ)
            if det_mask is not None and det_mask.shape[:2] == img.shape[:2]:
                # raster/manual boxes may cover only part of the drawn text: grow to whole lines
                region = np.zeros_like(det_mask)
                for x0, y0, x1, y1 in grow_rects:
                    region[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 255
                mask = grow_mask_to_lines(det_mask, region, line_h, vertical) if grow_rects \
                    else np.zeros_like(det_mask)
                # hidden lines grow too (the layer is often narrower than the drawn text), but
                # joined at word gaps (~0.3 line height) only, not at a bullet ~1 line away
                if hidden_rects:
                    hreg = np.zeros_like(det_mask)
                    for x0, y0, x1, y1 in hidden_rects:
                        hreg[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 255
                    hh = sorted(hidden_hs)[len(hidden_hs) // 2]
                    grown = grow_mask_to_lines(det_mask, hreg, 0.5 * hh, vertical, min_inside=0.3)
                    mask = np.maximum(mask, drop_dark_blobs(grown, _rgb(img), hreg))
                # + a glyph mask: raster/manual boxes without detector pixels, and every hidden
                # line (the raster detector drops thin glyphs such as "I", "l", "1")
                extra = text_mask_in_rects(img, [r for r in line_rects if not mask[r[1]:r[3], r[0]:r[2]].any()]
                                           + hidden_rects)
                mask = np.maximum(mask, extra)
                # big raster text (a tab's "131", a heading): the detector's mask covers part of
                # the strokes and none of a drop shadow - a ghost of the digits stayed. Its
                # glyphs too, grown with the line height
                for r in line_rects:
                    lh = (r[2] - r[0]) if vertical else (r[3] - r[1])
                    if lh >= 40:
                        mask = np.maximum(mask, text_mask_in_rects(img, [r], dilate=max(2, int(0.08 * lh))))
            else:
                mask = text_mask_in_rects(img, line_rects + hidden_rects)
            hl = highlight_mask(img, line_rects + hidden_rects, vertical)
            if hl.any():
                mask = np.maximum(mask, cv2.dilate(hl, np.ones((3, 3), np.uint8)))
            # text that stays (kept / untranslated lines of the same image) is never erased: the
            # line growing above joins rows whose diacritics touch the next line
            kept = [b for b in page.blocks if b not in blks and b.source in ('image', 'pdf_hidden') and b.image_ref
                    and b.image_ref.get('xref') == xref and b.image_ref.get('occurrence', 0) == occ
                    and b.has_text()]
            keep_rects = [geometry.pt_rect_to_img_px(tr, size, ln.bbox) for b in kept for ln in (b.lines or [])]
            # a raster label OCR read only some lines of ("Right / heart / border" as two lines):
            # its whole box stays, or the middle line is erased with a neighbour's row
            keep_rects += [geometry.pt_rect_to_img_px(tr, size, b.orig_xyxy or b.xyxy)
                           for b in kept if b.source == 'image']
            erase_rects = [geometry.pt_rect_to_img_px(tr, size, ln.bbox) for b in blks for ln in (b.lines or [])]
            mask = protect_rects(mask, keep_rects, erase_rects)
            if any(b.bubble for b in blks):
                mask[bubble_outline_mask(_rgb(img), tr, size, blks) > 0] = 0
            if not mask.any():
                LOGGER.info(f'page {page_idx} xref {xref}: empty mask, skipped')
                im.pop('inpainted', None)
                continue
            # crop windows must cover every masked pixel, not only the block boxes
            ys, xs = np.nonzero(mask)
            win = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            rects = blk_rects + [win] if len(blk_rects) < 2 else [win]
            out = self.inpaint(img, mask, rects)
            proj.save_inpainted(page_idx, xref, occ, out)
            written += 1
        return written
