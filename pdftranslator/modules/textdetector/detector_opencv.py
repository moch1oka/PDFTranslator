"""Light raster text detector (OpenCV morphology). No model download, CPU only.

Finds text lines in an embedded image (morphological gradient -> Otsu -> horizontal
closing -> contours), groups them into paragraphs and builds a glyph mask for inpainting.
Good for printed hardsub text on fairly clean backgrounds; use ``ctd``/MinerU for harder
pages.
"""
from typing import List, Tuple

import cv2
import numpy as np

from pdftranslator.utils.textblock import LineInfo, PdfTextBlock

from .base import TextDetectorBase, register_textdetectors


@register_textdetectors('opencv_text')
class OpenCVTextDetector(TextDetectorBase):
    params = {
        'min_text_height': {'value': 8, 'display_name': 'Min text height (px)'},
        'max_text_height_ratio': {'value': 0.25, 'display_name': 'Max text height / image height'},
        'mask_dilate': {'value': 2, 'display_name': 'Mask dilate (px)'},
        'description': 'OpenCV morphology text detector (no model).',
    }

    @staticmethod
    def _words_to_lines(words: List[List[float]]) -> List[List[float]]:
        """Chain word boxes left->right into lines: same row (vertical overlap >= 50% of the
        smaller height), similar height, horizontal gap <= 1.1 x line height."""
        lines: List[List[float]] = []
        for r in sorted(words, key=lambda r: r[0]):
            rh = r[3] - r[1]
            best = None
            for ln in lines:
                lh = ln[3] - ln[1]
                vov = min(r[3], ln[3]) - max(r[1], ln[1])
                gap = r[0] - ln[2]
                if vov >= 0.5 * min(rh, lh) and 0.5 <= rh / max(lh, 1e-6) <= 2.0 and -0.5 * lh <= gap <= 1.1 * max(lh, rh):
                    if best is None or gap < best[0]:
                        best = (gap, ln)
            if best is None:
                lines.append(list(r))
            else:
                ln = best[1]
                ln[0], ln[1], ln[2], ln[3] = min(ln[0], r[0]), min(ln[1], r[1]), max(ln[2], r[2]), max(ln[3], r[3])
        return lines

    def _detect(self, img: np.ndarray, proj=None) -> Tuple[np.ndarray, List[PdfTextBlock]]:
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        scale = 1.0
        if max(h, w) > 2400:
            scale = 2400 / max(h, w)
            gray_s = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            gray_s = gray
        grad = cv2.morphologyEx(gray_s, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        min_h = max(4, int(self.get_param_value('min_text_height') * scale))
        kw = max(9, int(min_h * 1.6))
        connected = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_h = self.get_param_value('max_text_height_ratio') * gray_s.shape[0]
        words = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if ch < min_h or ch > max_h or cw < ch * 0.3:
                continue
            fill = cv2.countNonZero(bw[y:y + ch, x:x + cw]) / float(cw * ch)
            if fill < 0.12:
                continue
            words.append([x / scale, y / scale, (x + cw) / scale, (y + ch) / scale])
        lines = self._words_to_lines(words)
        lines = [r for r in lines if (r[2] - r[0]) >= 1.2 * (r[3] - r[1])]
        lines.sort(key=lambda r: (r[1], r[0]))
        groups: List[List[List[float]]] = []
        for r in lines:
            rh = r[3] - r[1]
            placed = False
            for g in groups:
                last = g[-1]
                lh = last[3] - last[1]
                gap = r[1] - last[3]
                ov = min(r[2], last[2]) - max(r[0], last[0])
                if abs(rh - lh) <= 0.35 * max(rh, lh) and -0.3 * lh <= gap <= 0.9 * lh and ov > 0.2 * min(r[2] - r[0], last[2] - last[0]):
                    g.append(r)
                    placed = True
                    break
            if not placed:
                groups.append([r])
        mask = np.zeros((h, w), np.uint8)
        blocks: List[PdfTextBlock] = []
        for g in groups:
            for r in g:
                x0, y0, x1, y1 = [int(round(v)) for v in r]
                pad = max(1, (y1 - y0) // 8)
                x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
                crop = gray[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                _, t = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                if cv2.countNonZero(t) > t.size / 2:  # text is the minority class
                    t = 255 - t
                mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], t)
            blocks.append(PdfTextBlock(
                xyxy=[min(r[0] for r in g), min(r[1] for r in g), max(r[2] for r in g), max(r[3] for r in g)],
                source='image', lines=[LineInfo(bbox=list(r)) for r in g], text=[''] * len(g)))
        k = int(self.get_param_value('mask_dilate'))
        if k > 0:
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        return mask, blocks
