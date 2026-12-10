"""OCR base (BT ``modules/ocr/base.py``) without line joining (spec 2.2).

BT's ``run_ocr`` overwrote ``blk.text`` with ``postprocess(blk.get_text())`` -> lines got
joined. Here OCR results stay one string per source line and ``len(text) == len(lines)``.

Subclasses implement ``ocr_img(img RGB uint8) -> str`` (region engine). ``ocr_page``
crops every line of every requested block from the embedded image at native resolution
(or from the rasterised page) and fills ``blk.text[i]``.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from pdftranslator.pdf import geometry
from pdftranslator.pdf.rotation import angle_from_vector, rot_px
from pdftranslator.utils.registry import Registry
from pdftranslator.utils.textblock import LineInfo, PdfTextBlock, normalize_text

from ..base import BaseModule, DEFAULT_DEVICE, DEVICE_SELECTOR, LOGGER
from ..exceptions import ModuleRunError

OCR = Registry('OCR')
TextBlock = PdfTextBlock  # name used by modules ported from BT (type hints)


def register_OCR(name: str):
    def deco(cls):
        cls._registry_key = name
        OCR.register_module(name)(cls)
        return cls
    return deco


class OCRBase(BaseModule):
    line_level = True  # False: engine prefers whole-block crops (result split by '\n')
    # the engine returns inline markdown (**bold**, *italic*, <u>, colour spans, ^sup^...):
    # parsed into plain text + line styles (utils/richtext.py)
    markdown = False

    def ocr_img(self, img: np.ndarray) -> str:
        raise NotImplementedError

    def returns_markdown(self) -> bool:
        return bool(self.markdown)

    def _plain_and_rows(self, raw: str):
        """(plain text, styled rows) of one engine reply."""
        if not self.returns_markdown():
            return raw, []
        from pdftranslator.utils.richtext import parse_markdown, remap_styles, to_plain
        rows = []
        for ln in (raw or '').splitlines():
            if not ln.strip():
                continue
            sp = parse_markdown(ln)
            rows.append(remap_styles(sp, self._clean(to_plain(sp))))
        return '\n'.join(to_plain(r) for r in rows), rows

    def run_ocr(self, img: np.ndarray, blk_list: List[PdfTextBlock], conv=None, img_angle: int = 0) -> None:
        """OCR ``blk_list`` on ``img``; ``conv`` maps a pt rect to px rect of ``img``.
        ``img_angle``: direction of the image's x axis on the page (0/90/180/270); crops are
        turned so the text is horizontal for the engine (rotated pages, sideways scans)."""
        if not self.all_model_loaded():
            self.load_model()
        h, w = img.shape[:2]
        for blk in blk_list:
            if self.stop_requested():
                return
            rel = (int(getattr(blk, 'angle', 0) or 0) - int(img_angle)) % 360
            try:
                styled = []
                if self.line_level and blk.lines:
                    raws = []
                    for ln in blk.lines:
                        crop = self._crop(img, conv(ln.bbox) if conv else ln.bbox, w, h, pad_ratio=0.12)
                        raw, st = self._plain_and_rows(self.ocr_img(rot_px(crop, rel)) if crop is not None else '')
                        raws.append(raw)
                        styled.extend(st)
                    rows = [p for p in (raws[0] or '').splitlines() if p.strip()] if len(raws) == 1 else []
                    if len(rows) > 1 and not blk.angle and blk.direction == 'h':
                        self._split_rows(blk, rows)  # spec: OCR never joins lines
                    else:
                        blk.set_ocr_lines([self._clean(r) for r in raws])
                        self._drop_unread_lines(blk)
                else:
                    crop = self._crop(img, conv(blk.xyxy) if conv else blk.xyxy, w, h, pad_ratio=0.05)
                    raw, styled = self._plain_and_rows(
                        self.ocr_img(np.ascontiguousarray(rot_px(crop, rel))) if crop is not None else '')
                    self._assign_multiline(blk, raw)
                if styled:
                    blk.attach_line_styles(styled)
            except ModuleRunError:
                raise
            except Exception as e:
                raise ModuleRunError(f'{self.name}: {e}') from e

    @staticmethod
    def _clean(s: str) -> str:
        return normalize_text(' '.join((s or '').split()))

    def _split_rows(self, blk: PdfTextBlock, rows: List[str]) -> None:
        """A detector "line" box that holds several rows (raster detector merged a table or a
        label): one line per OCR row, evenly split, font size from the row pitch.

        >>> b = PdfTextBlock([0, 0, 100, 60], source='image', font_size=77, lines=[LineInfo(bbox=[0, 0, 100, 60])])
        >>> OCRBase._split_rows(OCRBase, b, ['one', 'two', 'three']); (b.text, len(b.lines), b.font_size)
        (['one', 'two', 'three'], 3, 16.0)
        """
        n = len(rows)
        hh = (blk.y1 - blk.y0) / n
        blk.lines = [LineInfo(bbox=[blk.x0, blk.y0 + i * hh, blk.x1, blk.y0 + (i + 1) * hh],
                              baseline=blk.y0 + (i + 0.8) * hh) for i in range(n)]
        blk.text = [self._clean(r) for r in rows]
        blk.font_size = min(float(blk.font_size or 1e9), max(4.0, round(hh * 0.8, 2)))
        blk.line_spacing = round(hh / blk.font_size, 3)

    @staticmethod
    def _drop_unread_lines(blk: PdfTextBlock) -> None:
        """Lines OCR read nothing in (a big '5' next to 'Unit', an icon) leave the block: they
        are neither erased nor covered by the translation, and no longer inflate its size.

        >>> b = PdfTextBlock([17, 10, 78, 88], source='image', font_size=50, text=['Unit', ''],
        ...                  lines=[LineInfo(bbox=[17, 10, 70, 30]), LineInfo(bbox=[20, 32, 78, 88])])
        >>> OCRBase._drop_unread_lines(b); (b.text, b.xyxy, b.font_size)
        (['Unit'], [17.0, 10.0, 70.0, 30.0], 25.64)
        """
        keep = [k for k, t in enumerate(blk.text) if t.strip()]
        if not keep or len(keep) == len(blk.lines) or len(blk.text) != len(blk.lines):
            return
        blk.lines = [blk.lines[k] for k in keep]
        blk.text = [blk.text[k] for k in keep]
        bb = [ln.bbox for ln in blk.lines]
        blk.xyxy = [min(r[0] for r in bb), min(r[1] for r in bb), max(r[2] for r in bb), max(r[3] for r in bb)]
        blk.xyxy = [float(v) for v in blk.xyxy]
        blk.orig_xyxy = list(blk.xyxy)
        if not blk.angle and blk.direction == 'h':
            hs = sorted(r[3] - r[1] for r in bb)
            blk.font_size = max(4.0, round(hs[len(hs) // 2] / 0.78, 2))
            if len(bb) >= 2:
                d = sorted(blk.lines[i + 1].baseline - blk.lines[i].baseline for i in range(len(bb) - 1))
                blk.line_spacing = round(d[len(d) // 2] / blk.font_size, 3)

    def _assign_multiline(self, blk: PdfTextBlock, raw: str) -> None:
        parts = [self._clean(p) for p in (raw or '').splitlines() if p.strip()]
        if blk.lines:
            blk.set_ocr_lines(parts)
        else:
            blk.text = parts
            if parts:  # no line geometry: split the block evenly
                n = len(parts)
                hh = (blk.y1 - blk.y0) / n
                blk.lines = [LineInfo(bbox=[blk.x0, blk.y0 + i * hh, blk.x1, blk.y0 + (i + 1) * hh],
                                      baseline=blk.y0 + (i + 0.8) * hh) for i in range(n)]

    @staticmethod
    def _crop(img, rect, w, h, pad_ratio=0.1) -> Optional[np.ndarray]:
        x0, y0, x1, y1 = rect
        pad = min(y1 - y0, x1 - x0) * pad_ratio  # line height, whatever the text direction
        x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        x1, y1 = int(min(w, x1 + pad)), int(min(h, y1 + pad))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        crop = img[y0:y1, x0:x1]
        if crop.ndim == 3 and crop.shape[2] == 4:
            crop = crop[..., :3]
        return np.ascontiguousarray(crop)

    def ocr_page(self, proj, page_idx: int, blocks: List[PdfTextBlock], stop_event=None) -> None:
        """Group blocks by the image they sit on, OCR each group on that image."""
        self.set_stop_event(stop_event)
        page = proj.page(page_idx)
        by_img = {}
        no_img = []
        for b in blocks:
            if b.image_ref:
                by_img.setdefault((b.image_ref['xref'], b.image_ref.get('occurrence', 0)), []).append(b)
            else:
                no_img.append(b)
        for (xref, occ), blks in by_img.items():
            im = page.image_entry(xref, occ)
            if im is None:
                no_img.extend(blks)
                continue
            img = proj.doc.extract_image(xref)  # OCR the original pixels, not the inpainted ones
            size = (img.shape[1], img.shape[0])
            tr = im['transform']
            self.run_ocr(img, blks, conv=lambda r, tr=tr, size=size: geometry.pt_rect_to_img_px(tr, size, r, clip=False),
                         img_angle=angle_from_vector(tr[0], tr[1]))
        if no_img:
            dpi = max(200, page.raster_dpi)
            img = proj.doc.render_page(page_idx, dpi)
            self.run_ocr(img, no_img, conv=lambda r: geometry.pt_to_raster_px(dpi, r))
