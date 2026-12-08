"""Windows OCR used as a raster text detector: finds and reads text lines in one pass.

Best for small printed labels in figures (anatomy drawings, charts) where box detectors
(ctd, OpenCV) give partial boxes around 6-10 px text: Windows OCR on the image upscaled
x2-x3 reads such labels whole. Blocks come out with their text already filled in (the
OCR step skips them unless 'OCR boxes that already have text' is on). Lines are never
joined; lines stacked under each other (a two-line label) form one block.
Needs Windows with an OCR language pack (``winsdk``).
"""
from __future__ import annotations

import re
from typing import List, Tuple

import cv2
import numpy as np

from pdftranslator.utils.textblock import LineInfo, PdfTextBlock

from .base import TextDetectorBase, register_textdetectors

_JUNK = re.compile(r'[.\-—–_„…·•~|:;,\'"`]{3,}')


def clean_line_text(text: str) -> str:
    """Drop leader dots / rule lines OCR reads next to a label.

    >>> clean_line_text('superior .......-..-......—.—')
    'superior'
    >>> clean_line_text('vena cava'), clean_line_text('----')
    ('vena cava', '')

    A dot at the end of a word is a hyphen read wrong ("Left hilum-" / "Left pulmonary"):

    >>> clean_line_text('Left hilum•'), clean_line_text('• Right atrium'), clean_line_text('(4•chamber view)')
    ('Left hilum-', 'Right atrium', '(4-chamber view)')
    """
    text = re.sub(r'(?<=[A-Za-z0-9])[•·](?=[A-Za-z0-9])', '-', text.strip())
    text = re.sub(r'(?<=[A-Za-z])[•·]$', '-', text)
    text = re.sub(r'^[•·]\s+', '', text)
    return ' '.join(_JUNK.sub(' ', text).split())


def split_words(words: List[Tuple[List[float], str]], gap_ratio: float = 1.5) -> List[List[Tuple[List[float], str]]]:
    """Split one OCR line where two words are far apart (two labels on the same row).

    >>> ws = [([0, 0, 30, 10], 'Right'), ([34, 0, 60, 10], 'atrium'), ([120, 0, 130, 10], 'B')]
    >>> [[t for _, t in g] for g in split_words(ws)]
    [['Right', 'atrium'], ['B']]
    """
    words = sorted(words, key=lambda w: w[0][0])
    out: List[List] = []
    for w in words:
        h = w[0][3] - w[0][1]
        if out and w[0][0] - out[-1][-1][0][2] <= gap_ratio * max(h, out[-1][-1][0][3] - out[-1][-1][0][1]):
            out[-1].append(w)
        else:
            out.append([w])
    return out


def starts_new_label(prev: str, text: str) -> bool:
    """A stacked line that opens a new label: it starts with a capital and the line above
    does not run on (hyphen, comma, slash, open bracket). Labels in a column are often
    spaced exactly like the lines of one label ("Pulmonary artery" / "Left main" /
    "coronary artery"), so the text has to decide.

    >>> [starts_new_label(p, t) for p, t in (('Pulmonary artery', 'Left main'), ('Left main', 'coronary artery'),
    ...                                      ('Horizontal long-axis', '(4-chamber view)'), ('Thoraco-', 'Acromial'))]
    [True, False, False, False]
    """
    p, t = prev.rstrip(), text.lstrip()
    if not p or not t or not t[0].isupper():
        return False
    if p[-1] in '-,/(' or p.count('(') > p.count(')'):
        return False
    return True


def group_label_lines(lines: List[List[float]], texts: List[str] = None) -> List[List[int]]:
    """Indices of lines grouped into blocks: same height (±40%), next line starts within
    0.8 line height below and the two overlap horizontally (centred / left-aligned labels);
    with ``texts``, a line that ``starts_new_label`` opens a block of its own.

    >>> group_label_lines([[40, 50, 80, 60], [25, 63, 95, 73], [30, 90, 85, 100], [200, 52, 230, 62]])
    [[0, 1], [3], [2]]
    >>> group_label_lines([[0, 0, 60, 10], [0, 12, 40, 22], [0, 24, 70, 34]], ['Pulmonary artery', 'Left main', 'coronary artery'])
    [[0], [1, 2]]
    """
    order = sorted(range(len(lines)), key=lambda k: (lines[k][1], lines[k][0]))
    groups: List[List[int]] = []
    closed = set()
    for k in order:
        r = lines[k]
        rh = r[3] - r[1]
        for gi, g in enumerate(groups):
            if gi in closed:
                continue
            last = lines[g[-1]]
            lh = last[3] - last[1]
            gap = r[1] - last[3]
            ov = min(r[2], last[2]) - max(r[0], last[0])
            if abs(rh - lh) <= 0.4 * max(rh, lh) and -0.3 * lh <= gap <= 0.8 * lh \
                    and ov > 0.3 * min(r[2] - r[0], last[2] - last[0]):
                if texts is not None and starts_new_label(texts[g[-1]], texts[k]):
                    closed.add(gi)  # the label above ends here
                    continue
                g.append(k)
                break
        else:
            groups.append([k])
    return groups


def unskew_rect(r: List[float], angle: float, cx: float, cy: float) -> List[float]:
    """A word box of Windows OCR back in image coordinates. When the engine finds the text
    skewed (``OcrResult.TextAngle``, clockwise degrees about the image centre) its word boxes
    are in the straightened image: a label on an ultrasound came out 15 px above itself. The
    box centre is turned back; the size stays (labels are upright, the skew is the engine's).

    >>> [round(v) for v in unskew_rect([24, 210, 114, 252], -7.5, 484.5, 316.5)]
    [16, 265, 106, 307]
    >>> unskew_rect([1, 2, 3, 4], 0.0, 50, 50)
    [1, 2, 3, 4]
    """
    if not angle:
        return list(r)
    import math
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    mx, my = (r[0] + r[2]) / 2.0 - cx, (r[1] + r[3]) / 2.0 - cy
    nx, ny = cx + mx * ca - my * sa, cy + mx * sa + my * ca
    hw, hh = (r[2] - r[0]) / 2.0, (r[3] - r[1]) / 2.0
    return [nx - hw, ny - hh, nx + hw, ny + hh]


def merge_readings(a: Tuple[List[List[float]], List[str]], b: Tuple[List[List[float]], List[str]],
                   ascii_only: bool = True) -> Tuple[List[List[float]], List[str]]:
    """Lines of two OCR passes over one image. A line of ``b`` that overlaps exactly one line
    of ``a`` (more than half of the smaller) replaces it when it reads cleaner
    (``reading_quality``); one that overlaps none is added; one that spans several lines of
    ``a`` is dropped (the first pass split them).

    >>> a = ([[0, 0, 40, 10], [0, 20, 30, 30]], ['iftight', 'P4t lower'])
    >>> b = ([[1, 0, 45, 10], [0, 40, 30, 50], [0, 19, 31, 31]], ['Right heart', 'lobe', 'Ro4t lower'])
    >>> merge_readings(a, b)[1]
    ['Right heart', 'P4t lower', 'lobe']
    """
    from pdftranslator.utils.ocrfix import reading_quality
    lines, texts = [list(r) for r in a[0]], list(a[1])

    def ov(r, q):
        iw = min(r[2], q[2]) - max(r[0], q[0])
        ih = min(r[3], q[3]) - max(r[1], q[1])
        if iw <= 0 or ih <= 0:
            return 0.0
        return iw * ih / max(1e-6, min((r[2] - r[0]) * (r[3] - r[1]), (q[2] - q[0]) * (q[3] - q[1])))
    n_a = len(lines)
    for r, t in zip(*b):
        hits = [i for i in range(n_a) if ov(lines[i], r) > 0.5]
        if not hits:
            if not any(ov(q, r) > 0.2 for q in lines):
                lines.append(list(r))
                texts.append(t)
        elif len(hits) == 1 and reading_quality(t, ascii_only) > reading_quality(texts[hits[0]], ascii_only):
            lines[hits[0]], texts[hits[0]] = list(r), t
    return lines, texts


def infer_align(lines: List[List[float]]) -> str:
    """Alignment of a multi-line label from its line edges (one line: 'left').

    >>> infer_align([[89.6, 101.5, 111.4, 107.1], [77.4, 109.6, 111.6, 117.1]])
    'right'
    >>> infer_align([[83.4, 170, 108, 177], [78, 180, 113.4, 185]]), infer_align([[10, 0, 50, 8], [10, 9, 30, 17]])
    ('center', 'left')
    """
    if len(lines) < 2:
        return 'left'
    h = sorted(r[3] - r[1] for r in lines)[len(lines) // 2]
    spread = lambda vals: max(vals) - min(vals)  # noqa: E731
    left, right = spread([r[0] for r in lines]), spread([r[2] for r in lines])
    centre = spread([(r[0] + r[2]) / 2 for r in lines])
    tol = 0.3 * h
    if left <= tol:
        return 'left'
    if right <= tol:
        return 'right'
    return 'center' if centre <= tol else 'left'


@register_textdetectors('windows_ocr_text')
class WindowsOCRTextDetector(TextDetectorBase):
    dependencies = ['winsdk']
    params = {
        'language_tag': {'type': 'editor', 'value': 'auto', 'display_name': 'Language tag (auto, en-US, ja-JP...; no Vietnamese)',
                         'description': 'auto: follow the translation source language'},
        'max_scale': {'value': 3.0, 'display_name': 'Max upscale',
                      'description': 'Images are upscaled (up to this factor, at most 2400 px) before OCR; '
                                     'small labels need x2-x3'},
        'mask_dilate': {'value': 2, 'display_name': 'Mask dilate (px)'},
        'description': 'Windows OCR as detector: reads small labels in figures whole (Windows only).',
    }
    _load_model_keys = {'_ocr'}

    def __init__(self, **params):
        super().__init__(**params)
        self._ocr = None

    def _load_model(self):
        from pdftranslator.modules.ocr.ocr_windows import OCRWindows
        ocr = OCRWindows(language_tag={'value': self.get_param_value('language_tag')})
        ocr.load_model()
        self._ocr = ocr

    def _recognize(self, img: np.ndarray):
        import asyncio
        from pdftranslator.modules.ocr.ocr_windows import _winrt
        _, BitmapPixelFormat, SoftwareBitmap, _, DataWriter = _winrt()
        rgba = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)
        h, w = rgba.shape[:2]
        wr = DataWriter()
        wr.write_bytes(rgba.tobytes())
        sb = SoftwareBitmap.create_copy_from_buffer(wr.detach_buffer(), BitmapPixelFormat.RGBA8, w, h)

        async def run():
            return await self._ocr.engine.recognize_async(sb)
        return asyncio.run(run())

    def read_lines(self, img: np.ndarray, max_scale: float = None) -> Tuple[List[List[float]], List[str]]:
        """OCR lines of ``img`` (RGB): boxes in ``img`` pixels and cleaned texts.

        Without ``max_scale`` (detecting), the image is read twice: as it is, and in grey one
        step larger. Small labels on photos and X-rays read differently each time ("iftight
        jorder" / "Right heart border"); per line the cleaner reading is kept
        (``merge_readings``) and lines only one pass found are added."""
        if not self.all_model_loaded():
            self.load_model()
        if not self._ocr.all_model_loaded():  # 'auto' language followed a new source language
            self._ocr.load_model()
        h, w = img.shape[:2]
        ms = float(self.get_param_value('max_scale')) if max_scale is None else max_scale
        first = self._read_once(img, ms)
        if max_scale is not None or 2400.0 / max(h, w) <= 1.0:
            return first
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        second = self._read_once(gray, ms + 1.0)
        return merge_readings(first, second, ascii_only=self._ocr_is_english())

    def _ocr_is_english(self) -> bool:
        try:
            return str(getattr(self._ocr, '_tag', '') or '').lower().startswith('en')
        except Exception:
            return False

    def _read_once(self, img: np.ndarray, ms: float) -> Tuple[List[List[float]], List[str]]:
        h, w = img.shape[:2]
        s = max(1.0, min(ms, 2400.0 / max(h, w)))
        big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else img
        res = self._recognize(np.ascontiguousarray(big))
        angle = float(res.text_angle or 0.0)
        bh, bw = big.shape[:2]
        lines: List[List[float]] = []
        texts: List[str] = []
        for ln in res.lines:
            words = []
            for wd in ln.words:
                r = wd.bounding_rect
                x0, y0, x1, y1 = unskew_rect([r.x, r.y, r.x + r.width, r.y + r.height], angle, bw / 2.0, bh / 2.0)
                words.append(([x0 / s, y0 / s, x1 / s, y1 / s], wd.text))
            for part in split_words(words):
                t = clean_line_text(' '.join(t for _, t in part))
                if not any(c.isalnum() for c in t):
                    continue
                keep = [b for b, wt in part if clean_line_text(wt)] or [b for b, _ in part]
                lines.append([min(b[0] for b in keep), min(b[1] for b in keep),
                              max(b[2] for b in keep), max(b[3] for b in keep)])
                texts.append(t)
        return lines, texts

    def _detect(self, img: np.ndarray, proj=None) -> Tuple[np.ndarray, List[PdfTextBlock]]:
        h, w = img.shape[:2]
        lines, texts = self.read_lines(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mask = np.zeros((h, w), np.uint8)
        blocks: List[PdfTextBlock] = []
        for g in group_label_lines(lines, texts):
            for k in g:
                # OCR word boxes are tight and small JPEG text has soft edges: pad generously
                x0, y0, x1, y1 = [int(round(v)) for v in lines[k]]
                pad = max(2, int(round((y1 - y0) * 0.3)))
                x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
                crop = gray[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                _, t = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                if cv2.countNonZero(t) > t.size / 2:  # text is the minority class
                    t = 255 - t
                mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], t)
            rs = [lines[k] for k in g]
            blocks.append(PdfTextBlock(
                xyxy=[min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)],
                source='image', lines=[LineInfo(bbox=list(r)) for r in rs], text=[texts[k] for k in g],
                align=infer_align(rs)))
        k = int(self.get_param_value('mask_dilate'))
        if k > 0:
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        return mask, blocks
