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


def highlight_mask(img: np.ndarray, rects, vertical: bool = False) -> np.ndarray:
    """Colour patches behind erased lines (a word highlighted in light blue): pixels around a
    line rect clearly more saturated than its surroundings, where the surroundings are
    plain (white / grey paper). Left in place they float as empty boxes once the line is
    redrawn elsewhere. Coloured backgrounds (header bars, pictures) are left alone.

    >>> img = np.full((40, 100, 3), 250, np.uint8); img[12:28, 30:50] = (240, 225, 200)  # light blue box (RGB)
    >>> img[16:24, 33:47] = 20                                                            # the word on it
    >>> m = highlight_mask(img, [[25, 15, 80, 25]]); bool(m[13, 31]), bool(m[5, 31]), int(m[20, 70])
    (True, False, 0)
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
                    mask = np.maximum(mask, grow_mask_to_lines(det_mask, hreg, 0.5 * hh, vertical, min_inside=0.3))
                # + a glyph mask: raster/manual boxes without detector pixels, and every hidden
                # line (the raster detector drops thin glyphs such as "I", "l", "1")
                extra = text_mask_in_rects(img, [r for r in line_rects if not mask[r[1]:r[3], r[0]:r[2]].any()]
                                           + hidden_rects)
                mask = np.maximum(mask, extra)
            else:
                mask = text_mask_in_rects(img, line_rects + hidden_rects)
            hl = highlight_mask(img, line_rects + hidden_rects, vertical)
            if hl.any():
                mask = np.maximum(mask, cv2.dilate(hl, np.ones((3, 3), np.uint8)))
            # text that stays (kept / untranslated lines of the same image) is never erased: the
            # line growing above joins rows whose diacritics touch the next line
            keep_rects = [geometry.pt_rect_to_img_px(tr, size, ln.bbox)
                          for b in page.blocks if b not in blks and b.source in ('image', 'pdf_hidden') and b.image_ref
                          and b.image_ref.get('xref') == xref and b.image_ref.get('occurrence', 0) == occ
                          and b.has_text() for ln in (b.lines or [])]
            erase_rects = [geometry.pt_rect_to_img_px(tr, size, ln.bbox) for b in blks for ln in (b.lines or [])]
            mask = protect_rects(mask, keep_rects, erase_rects)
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
