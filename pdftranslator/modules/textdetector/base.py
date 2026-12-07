"""Text detector base (BT ``modules/textdetector/base.py`` + PDF page contract).

Kept from BT: ``_detect(img RGB uint8, proj) -> (mask HxW uint8 0/255, List[block])`` in the
pixel space of ``img``. New: ``detect_page`` (spec 5.1) works on a PDF page and returns
blocks in pt. Its default implementation runs ``_detect`` on every embedded image at
native resolution (or on the rasterised page when ``full_page_raster``), maps px -> pt and
tags blocks ``source='image'``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from pdftranslator.pdf import geometry
from pdftranslator.pdf.rotation import angle_from_vector, from_frame, rot_px, to_frame
from pdftranslator.utils.registry import Registry
from pdftranslator.utils.textblock import LineInfo, PdfTextBlock

from ..base import BaseModule, DEFAULT_DEVICE, DEVICE_SELECTOR, LOGGER
from ..exceptions import ModuleRunError

TEXTDETECTORS = Registry('textdetectors')


def register_textdetectors(name: str):
    def deco(cls):
        cls._registry_key = name
        TEXTDETECTORS.register_module(name)(cls)
        return cls
    return deco


@dataclass
class DetectResult:
    blocks: List[PdfTextBlock] = field(default_factory=list)
    masks: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)  # (xref, occurrence) -> mask
    image_regions: List[List[float]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)  # non-fatal: shown to the user, page still done


_ASCENDING = set('bdfhiklt0123456789!?/\\()[]{}|%&#@$')
_DESCENDING = set('gjpqy,;()[]{}|')


def ink_em(text: str):
    """(top, bottom) of the ink of ``text`` in em, measured from the baseline (bottom is
    the descender depth), for a typical sans/serif Latin font; None if unknown.

    >>> ink_em('vena cava'), ink_em('Internal'), ink_em('jugular vein'), ink_em('  ')
    ((0.52, 0.0), (0.72, 0.0), (0.72, 0.21), None)
    """
    chars = [c for c in text if not c.isspace()]
    if not chars or not any(c.isalnum() for c in chars):
        return None
    top = 0.72 if any(c in _ASCENDING or c.isupper() or (c.isalpha() and not c.isascii()) for c in chars) else 0.52
    return top, (0.21 if any(c in _DESCENDING for c in chars) else 0.0)


class TextDetectorBase(BaseModule):
    _postprocess_hooks = []

    def detect(self, img: np.ndarray, proj=None):
        if not self.all_model_loaded():
            self.load_model()
        if img.ndim == 3 and img.shape[-1] == 4:
            img = np.ascontiguousarray(img[..., :3])
        try:
            mask, blk_list = self._detect(img, proj)
        except ModuleRunError:
            raise
        except Exception as e:
            raise ModuleRunError(f'{self.name}: {e}') from e
        for blk in blk_list:
            blk.det_model = self.name
        return mask, blk_list

    def _detect(self, img: np.ndarray, proj=None) -> Tuple[np.ndarray, List[PdfTextBlock]]:
        raise NotImplementedError

    # ---- PDF page contract ---------------------------------------------------
    def detect_page(self, proj, page_idx: int, existing: List[PdfTextBlock], stop_event=None,
                    full_page_raster: bool = False) -> DetectResult:
        res = DetectResult()
        doc = proj.doc
        page = proj.page(page_idx)
        if full_page_raster:
            # detect on the page as displayed (/Rotate applied), map back to unrotated space
            dpi = page.raster_dpi
            rot = int(doc.page(page_idx).rotation or 0)
            W, H = page.size_pt
            img = np.ascontiguousarray(rot_px(doc.render_page(page_idx, dpi), rot))
            mask, blks = self.detect(img, proj)
            for b in blks:
                self._px_block_to_pt(b, lambda r: from_frame(geometry.raster_px_to_pt(dpi, r), W, H, rot))
                b.source = 'image'
                b.angle = (rot + b.angle) % 360   # detector angle is relative to the raster
                self._frame_metrics(b)
            res.blocks.extend(blks)
            return res
        for im in page.images:
            if stop_event is not None and stop_event.is_set():
                break
            xref, occ = int(im['xref']), int(im.get('occurrence', 0))
            try:  # always detect on the original pixels (inpainted copies hide handled text)
                img = doc.extract_image(xref)
            except Exception as e:
                LOGGER.warning(f'Cannot extract image xref={xref}: {e}')
                continue
            if img.shape[0] < 16 or img.shape[1] < 16:
                continue
            mask, blks = self.detect(img, proj)
            tr, size = im['transform'], (img.shape[1], img.shape[0])
            ang = angle_from_vector(tr[0], tr[1])  # text runs along the image's x axis
            for b in blks:
                self._px_block_to_pt(b, lambda r: geometry.img_rect_to_pt(tr, size, r))
                b.source = 'image'
                b.image_ref = {'page': page_idx, 'xref': xref, 'occurrence': occ}
                if ang or b.angle:   # detector angle is relative to the image's x axis
                    b.angle = (ang + b.angle) % 360
                    self._frame_metrics(b)
            res.blocks.extend(blks)
            if mask is not None:
                res.masks[(xref, occ)] = mask
        return res

    @staticmethod
    def _px_block_to_pt(b: PdfTextBlock, conv) -> None:
        b.xyxy = conv(b.xyxy)
        b.orig_xyxy = list(b.xyxy)
        for ln in b.lines:
            ln.bbox = conv(ln.bbox)
        if b.lines and b.direction == 'v':   # stacked (CJK) columns: size from column width
            widths = sorted(ln.bbox[2] - ln.bbox[0] for ln in b.lines)
            b.font_size = max(4.0, round(widths[len(widths) // 2] / 0.9, 2))
            if len(b.lines) >= 2:
                cx = sorted(((ln.bbox[0] + ln.bbox[2]) / 2 for ln in b.lines), reverse=True)
                d = sorted(cx[i] - cx[i + 1] for i in range(len(cx) - 1))
                b.line_spacing = round(d[len(d) // 2] / b.font_size, 3)
        elif b.lines and len(b.text) == len(b.lines) and all(ink_em(t) for t in b.text):
            # text known at detection (OCR detectors) and boxes tight on the ink: size and
            # baseline from which letters reach the ascender / descender
            sizes, tall = [], []
            for ln, t in zip(b.lines, b.text):
                top, bot = ink_em(t)
                sizes.append((ln.bbox[3] - ln.bbox[1]) / (top + bot))
                if top > 0.6:   # x-height-only lines ('vena cava') vary more between fonts
                    tall.append(sizes[-1])
            use = sorted(tall or sizes)
            b.font_size = max(4.0, round(use[(len(use) - 1) // 2], 2))
            for ln, t in zip(b.lines, b.text):
                ln.baseline = ln.bbox[3] - ink_em(t)[1] * b.font_size
            if len(b.lines) >= 2:
                diffs = sorted(b.lines[i + 1].baseline - b.lines[i].baseline for i in range(len(b.lines) - 1))
                b.line_spacing = round(diffs[len(diffs) // 2] / b.font_size, 3)
        elif b.lines:
            heights = sorted(ln.bbox[3] - ln.bbox[1] for ln in b.lines)
            h = heights[len(heights) // 2]
            for ln in b.lines:
                ln.baseline = ln.bbox[3] - 0.22 * (ln.bbox[3] - ln.bbox[1])
            # a text line's ink box is roughly 0.75-0.8 of the em size (Latin with descenders)
            b.font_size = max(4.0, round(h / 0.78, 2))
            if len(b.lines) >= 2:
                diffs = sorted(b.lines[i + 1].baseline - b.lines[i].baseline for i in range(len(b.lines) - 1))
                b.line_spacing = round(diffs[len(diffs) // 2] / b.font_size, 3)
        else:
            b.font_size = max(4.0, round((b.xyxy[3] - b.xyxy[1]) * 0.8, 2))

    @staticmethod
    def _frame_metrics(b: PdfTextBlock) -> None:
        """Rotated block: line order, baselines, size and spacing measured in its frame
        (only distances matter, so the frame offset is irrelevant)."""
        if not b.angle:
            return
        fr = lambda r: to_frame(r, 0.0, 0.0, b.angle)  # noqa: E731
        order = sorted(range(len(b.lines)), key=lambda k: (fr(b.lines[k].bbox)[1], fr(b.lines[k].bbox)[0]))
        b.lines = [b.lines[k] for k in order]
        if len(b.text) == len(order):
            b.text = [b.text[k] for k in order]
        if not b.lines:
            f = fr(b.xyxy)
            b.font_size = max(4.0, round((f[3] - f[1]) * 0.8, 2))
            return
        boxes = [fr(ln.bbox) for ln in b.lines]
        for ln, f in zip(b.lines, boxes):
            ln.baseline = f[3] - 0.22 * (f[3] - f[1])
        hs = sorted(f[3] - f[1] for f in boxes)
        b.font_size = max(4.0, round(hs[len(hs) // 2] / 0.78, 2))
        if len(b.lines) >= 2:
            d = sorted(b.lines[i + 1].baseline - b.lines[i].baseline for i in range(len(b.lines) - 1))
            b.line_spacing = round(d[len(d) // 2] / b.font_size, 3)
