"""Text block data model for PDF pages (replaces BallonsTranslator ``utils/textblock.py``).

Coordinates are PDF points (float) in PyMuPDF page space of the *unrotated* page (origin
top-left; ``page.rect`` only for pages without /Rotate). PyMuPDF text extraction, image info,
redaction, TextWriter and insert_image all use this space; display applies /Rotate.
``angle`` is the text direction in that space (90 = runs upward, as on a /Rotate 90 page
that displays upright); fit and layout run in the matching rotated frame (pdf/rotation.py).
Source text is stored line by line and never joined back (spec 2.2); ``translation_input``
builds the joined string only as translator input.
"""
from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .logger import logger as LOGGER

SOURCES = ('pdf_text', 'pdf_hidden', 'image')
ALIGNS = ('left', 'center', 'right', 'justify')
DIRECTIONS = ('h', 'v')
FIT_STATES = ('none', 'fitted', 'reverted', 'manual')


def new_block_id() -> str:
    return uuid.uuid4().hex[:12]


def normalize_text(s: str) -> str:
    """NFC + non-breaking space -> space (PyMuPDF may return ``\\xa0``)."""
    return unicodedata.normalize('NFC', s.replace('\xa0', ' '))


def _round_box(b) -> List[float]:
    return [round(float(v), 2) for v in b]


@dataclass
class LineInfo:
    bbox: List[float]
    baseline: float = 0.0
    text: str = ''

    def to_dict(self) -> Dict:
        return {'bbox': _round_box(self.bbox), 'baseline': round(float(self.baseline), 2), 'text': self.text}

    @classmethod
    def from_dict(cls, d: Dict) -> 'LineInfo':
        return cls(bbox=list(d.get('bbox', [0, 0, 0, 0])), baseline=float(d.get('baseline', 0.0)), text=str(d.get('text', '')))


@dataclass
class PdfTextBlock:
    xyxy: List[float]
    source: str = 'image'
    id: str = field(default_factory=new_block_id)
    det_model: str = ''
    orig_xyxy: Optional[List[float]] = None
    fit_xyxy: Optional[List[float]] = None
    lines: List[LineInfo] = field(default_factory=list)
    text: List[str] = field(default_factory=list)
    translation: str = ''
    direction: str = 'h'
    align: str = 'left'
    font_family: str = 'Times New Roman'
    font_file: Optional[str] = None
    font_size: float = 12.0
    color: List[int] = field(default_factory=lambda: [0, 0, 0])
    bold: bool = False
    italic: bool = False
    line_spacing: float = 1.15
    letter_spacing: float = 0.0
    image_ref: Optional[Dict] = None
    caution: Optional[Dict] = None
    fit_state: str = 'none'
    locked: bool = False
    angle: int = 0      # text baseline direction in page space: 0/90/180/270 (see pdf/rotation.py)
    # keep the original text untouched (no erase/inpaint/translation): '' no, 'auto' = already in
    # the target language / nothing to translate (pipeline check), 'same' = the translator gave
    # it back unchanged, 'user' = kept by hand, 'never' = always translate (set by hand)
    keep_original: str = ''
    role: str = ''      # '' text, 'table_cell', 'figure_label' (from the layout, e.g. MinerU)

    FIELDS = ('id', 'source', 'det_model', 'xyxy', 'orig_xyxy', 'fit_xyxy', 'lines', 'text', 'translation',
              'direction', 'angle', 'align', 'font_family', 'font_file', 'font_size', 'color', 'bold', 'italic',
              'line_spacing', 'letter_spacing', 'image_ref', 'caution', 'fit_state', 'locked', 'keep_original',
              'role')

    def __post_init__(self):
        self.xyxy = [float(v) for v in self.xyxy]
        try:
            self.angle = int(round(float(self.angle or 0) / 90.0)) * 90 % 360
        except (TypeError, ValueError):
            self.angle = 0
        if self.orig_xyxy is None:
            self.orig_xyxy = list(self.xyxy)
        if self.source not in SOURCES:
            LOGGER.warning(f'Unknown block source {self.source!r}, using "image"')
            self.source = 'image'
        if self.align not in ALIGNS:
            self.align = 'left'
        if self.direction not in DIRECTIONS:
            self.direction = 'h'
        self.normalize_lines()

    # ---- geometry -------------------------------------------------------
    @property
    def x0(self) -> float: return self.xyxy[0]
    @property
    def y0(self) -> float: return self.xyxy[1]
    @property
    def x1(self) -> float: return self.xyxy[2]
    @property
    def y1(self) -> float: return self.xyxy[3]
    @property
    def width(self) -> float: return self.xyxy[2] - self.xyxy[0]
    @property
    def height(self) -> float: return self.xyxy[3] - self.xyxy[1]

    @property
    def keeps_original(self) -> bool:
        return self.keep_original in ('auto', 'same', 'user')

    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    # ---- text -----------------------------------------------------------
    def normalize_lines(self) -> None:
        """Keep ``len(text) == len(lines)``; damaged/missing lines become ''."""
        if not self.lines:
            return
        n = len(self.lines)
        if len(self.text) < n:
            self.text = list(self.text) + [''] * (n - len(self.text))
        elif len(self.text) > n:
            extra = ' '.join(t for t in self.text[n - 1:] if t)
            self.text = list(self.text[:n - 1]) + [extra]

    def set_ocr_lines(self, texts: List[str]) -> None:
        self.text = [normalize_text(t) for t in texts]
        self.normalize_lines()

    def source_lines(self) -> List[str]:
        return list(self.text)

    def has_text(self) -> bool:
        return any(t.strip() for t in self.text)

    def translation_input(self) -> str:
        """Join source lines for the translator only (never written back to ``text``)."""
        out = ''
        for t in self.text:
            t = t.strip()
            if not t:
                continue
            if not out:
                out = t
            elif re.search(r'[A-Za-zÀ-ỹ]-$', out) and t[:1].islower():
                out = out[:-1] + t  # re-join a word hyphenated at the line end
            else:
                out += ' ' + t
        return out

    # ---- (de)serialization ----------------------------------------------
    def to_dict(self) -> Dict:
        d = {}
        for k in self.FIELDS:
            v = getattr(self, k)
            if k in ('xyxy', 'orig_xyxy', 'fit_xyxy') and v is not None:
                v = _round_box(v)
            elif k == 'lines':
                v = [ln.to_dict() for ln in v]
            elif k == 'font_size':
                v = round(float(v), 2)
            d[k] = v
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> 'PdfTextBlock':
        kwargs = {}
        for k, v in d.items():
            if k not in cls.FIELDS:
                LOGGER.warning(f'Unknown text block field ignored: {k}')
                continue
            kwargs[k] = v
        kwargs['lines'] = [LineInfo.from_dict(x) for x in kwargs.get('lines', []) or []]
        if 'xyxy' not in kwargs:
            raise ValueError('text block without xyxy')
        return cls(**kwargs)


def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def intersection_area(a, b) -> float:
    """Intersection area (BT's ``union_area`` actually computed this)."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def merge_detections(existing: List[PdfTextBlock], new: List[PdfTextBlock], iou_thr: float = 0.5,
                     contain_thr: float = 0.8) -> List[PdfTextBlock]:
    """Keep every existing block; add new ones that do not duplicate an existing block.

    New blocks are taken text-layer first (``pdf_text``, ``pdf_hidden``, then ``image``): a
    coarse raster box listed before them must not swallow the exact text-layer blocks.
    A raster (``image``) box is also a duplicate when text-layer blocks (padded by half their
    font size) reach most of its rows and most of its columns: the same text, seen coarsely
    (paragraph of uneven lines, table, a line inside a framed box).

    >>> a = PdfTextBlock([0, 0, 10, 10]); b = PdfTextBlock([1, 1, 9, 9]); c = PdfTextBlock([20, 0, 30, 10])
    >>> [blk is c for blk in merge_detections([a], [b, c])]
    [False, True]
    >>> big = PdfTextBlock([0, 0, 100, 40], source='image')
    >>> cols = [PdfTextBlock([x, 4, x + 25, 36], source='pdf_hidden', font_size=12) for x in (5, 38, 70)]
    >>> [b.source for b in merge_detections([], [big] + cols)]
    ['pdf_hidden', 'pdf_hidden', 'pdf_hidden']
    """
    prio = {'pdf_text': 0, 'pdf_hidden': 1}
    out = list(existing)
    for nb in sorted(new, key=lambda b: prio.get(b.source, 2)):
        dup = False
        na = nb.area()
        covered = 0.0
        for ob in out:
            if iou(nb.xyxy, ob.xyxy) >= iou_thr:
                dup = True
                break
            inter = intersection_area(nb.xyxy, ob.xyxy)
            if na > 0 and inter / na >= contain_thr:
                dup = True
                break
            covered += inter
        # a new box spanning several existing boxes (e.g. raster lines over two hidden-text
        # paragraphs) is also a duplicate when the existing boxes together cover it
        if not dup and na > 0 and covered / na >= contain_thr:
            dup = True
        if not dup and na > 0 and nb.source == 'image':
            rows, cols = _text_layer_cover(nb.xyxy, out)
            dup = rows >= 0.6 and cols >= 0.6
        if not dup:
            out.append(nb)
    return sort_blocks(out)


def _text_layer_cover(box, blocks, n: int = 32):
    """(rows, cols): share of ``box``'s rows / columns (n samples each) that some text-layer
    block, padded by half its font size and clipped to ``box``, reaches.

    >>> tl = [PdfTextBlock([0, 0, 90, 12], source='pdf_hidden', font_size=12),
    ...       PdfTextBlock([0, 19, 40, 31], source='pdf_hidden', font_size=12)]
    >>> [round(v, 2) for v in _text_layer_cover([0, 0, 100, 31], tl)]
    [1.0, 0.97]
    """
    pads = []
    for b in blocks:
        if b.source not in ('pdf_text', 'pdf_hidden'):
            continue
        p = 0.5 * float(b.font_size or 0)
        r = [b.xyxy[0] - p, b.xyxy[1] - p, b.xyxy[2] + p, b.xyxy[3] + p]
        if intersection_area(r, box) > 0:
            pads.append(r)
    if not pads:
        return 0.0, 0.0
    x0, y0, x1, y1 = box
    ys = [y0 + (j + 0.5) * (y1 - y0) / n for j in range(n)]
    xs = [x0 + (i + 0.5) * (x1 - x0) / n for i in range(n)]
    rows = sum(any(r[1] <= y <= r[3] for r in pads) for y in ys) / n
    cols = sum(any(r[0] <= x <= r[2] for r in pads) for x in xs) / n
    return rows, cols


def sort_blocks(blocks: List[PdfTextBlock]) -> List[PdfTextBlock]:
    """Top-to-bottom, then left-to-right (rows grouped by vertical overlap)."""
    blocks = sorted(blocks, key=lambda b: (b.y0, b.x0))
    rows: List[List[PdfTextBlock]] = []
    for b in blocks:
        if rows:
            r = rows[-1]
            ry1 = max(x.y1 for x in r)
            if b.y0 < ry1 - 0.5 * min(b.height, min(x.height for x in r)):
                r.append(b)
                continue
        rows.append([b])
    out = []
    for r in rows:
        out.extend(sorted(r, key=lambda b: b.x0))
    return out
