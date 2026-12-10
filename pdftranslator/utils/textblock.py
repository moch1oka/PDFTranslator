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
from typing import Dict, List, Optional, Sequence, Tuple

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
    # inline styles of the line's source text: [[start, end, {'b': 1, 'i': 1, 'u': 1, 's': 1,
    # 'c': '#rrggbb', 'sup'/'sub': 1}], ...] char ranges (utils/richtext.py)
    styles: List = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = {'bbox': _round_box(self.bbox), 'baseline': round(float(self.baseline), 2), 'text': self.text}
        if self.styles:
            d['styles'] = self.styles
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> 'LineInfo':
        return cls(bbox=list(d.get('bbox', [0, 0, 0, 0])), baseline=float(d.get('baseline', 0.0)),
                   text=str(d.get('text', '')), styles=list(d.get('styles') or []))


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
    # it back unchanged, 'unreadable' = OCR'd label read as nonsense ('P4t lower'), 'unfit' = text in an image the
    # translation cannot fit without breaking a word (kept, flagged), 'user' = kept
    # by hand, 'never' = always translate (set by hand)
    keep_original: str = ''
    role: str = ''      # '' text, 'table_cell', 'figure_label' (from the layout, e.g. MinerU)
    # closed speech bubble around raster text (pt): 'box', usable 'rects', 'fill', 'stroke',
    # 'stroke_w', 'radius'; 'draw' = a larger bubble the fit step drew for a longer translation
    bubble: Optional[Dict] = None
    # format of ``translation``: '' plain text, 'md' markdown with inline styles (bold, italic,
    # underline, colour... utils/richtext.py), set when the source lines carry styles
    markup: str = ''

    FIELDS = ('id', 'source', 'det_model', 'xyxy', 'orig_xyxy', 'fit_xyxy', 'lines', 'text', 'translation',
              'direction', 'angle', 'align', 'font_family', 'font_file', 'font_size', 'color', 'bold', 'italic',
              'line_spacing', 'letter_spacing', 'image_ref', 'caution', 'fit_state', 'locked', 'keep_original',
              'role', 'bubble', 'markup')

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
        return self.keep_original in ('auto', 'same', 'user', 'unreadable', 'unfit')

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

    def _line_len(self, i: int) -> Optional[float]:
        if len(self.lines) != len(self.text):
            return None
        b = self.lines[i].bbox
        return (b[2] - b[0]) if (self.direction == 'h') == (self.angle in (0, 180)) else (b[3] - b[1])

    def translation_input(self) -> str:
        """Join source lines for the translator only (never written back to ``text``).

        A sentence that ends a line on purpose keeps its line break ("Cathy loves running." /
        "It is said that..."): the next line starts a new sentence, and either the line is
        much shorter than the block's longest, or the next line's first word would still
        have fitted on it (so the typesetter did not wrap there, the author broke the line).

        >>> b = PdfTextBlock([0, 0, 300, 40], font_size=10, lines=[LineInfo([0, 0, 120, 14]), LineInfo([0, 18, 300, 32]),
        ...                  LineInfo([0, 36, 280, 50]), LineInfo([0, 54, 290, 68])],
        ...                  text=['Cathy loves running.', 'lt is said that she runs ten miles a day. Every', 'day. She is fit-', 'ter than me.'])
        >>> b.translation_input()
        'Cathy loves running.\\nlt is said that she runs ten miles a day. Every day. She is fitter than me.'
        >>> b.lines[0].bbox[2], b.text[0] = 280, 'The strike started three weeks ago.'
        >>> b.translation_input().split('\\n')[0]
        'The strike started three weeks ago.'
        >>> b.lines[0].bbox[2] = 296    # "lt" (~6 pt) would not fit: a normal wrap
        >>> '\\n' in b.translation_input()
        False
        >>> PdfTextBlock([0, 0, 50, 20], source='image', text=['Coracoid process-', 'scapula']).translation_input()
        'Coracoid process-scapula'
        >>> PdfTextBlock([0, 0, 300, 40], text=['You ask: ........................ .', 'She says: .']).translation_input()
        'You ask: ........................ .\\nShe says: .'
        >>> PdfTextBlock([0, 0, 50, 20], text=['the process-', 'scapula'], lines=[LineInfo([0, 0, 50, 9]), LineInfo([0, 10, 50, 19])]).translation_input()
        'the process-scapula'
        """
        return ''.join(c for c, _ in self._joined_chars())

    def translation_input_spans(self):
        """:meth:`translation_input` with the inline styles of the source lines (richtext spans).

        >>> b = PdfTextBlock([0, 0, 50, 20], source='image', lines=[LineInfo([0, 0, 50, 9]), LineInfo([0, 10, 50, 19])])
        >>> from .richtext import parse_markdown, to_markdown
        >>> b.set_styled_lines([parse_markdown('the **left** ven-'), parse_markdown('*tricle*')])
        >>> b.text, b.has_styles(), to_markdown(b.translation_input_spans())
        (['the left ven-', 'tricle'], True, 'the **left** ven*tricle*')
        """
        from .richtext import spans_from_chars
        return spans_from_chars(self._joined_chars())

    def line_spans(self, i: int):
        from .richtext import Span, spans_from_ranges
        t = self.text[i] if i < len(self.text) else ''
        st = self.lines[i].styles if i < len(self.lines) and len(self.lines) == len(self.text) else None
        return spans_from_ranges(t, st) if st else ([Span(t)] if t else [])

    def has_styles(self) -> bool:
        return len(self.lines) == len(self.text) and any(ln.styles for ln in self.lines)

    def set_styled_lines(self, spans_per_line) -> None:
        """Source lines from styled spans (OCR markdown): plain text in ``text``, styles on the
        lines; a style every char of the block shares becomes the block's own (``bold``...)."""
        from .richtext import to_plain
        self.set_ocr_lines([to_plain(s) for s in spans_per_line])
        self.attach_line_styles(spans_per_line)

    def attach_line_styles(self, rows) -> None:
        """Put styled rows (richtext span lists) on the lines whose text they spell, in order;
        bold / italic shared by every char of the block becomes the block's own style.

        >>> from .richtext import parse_markdown
        >>> b = PdfTextBlock([0, 0, 50, 20], lines=[LineInfo([0, 0, 50, 9]), LineInfo([0, 10, 50, 19])], text=['Unit 4', 'Past'])
        >>> b.attach_line_styles([parse_markdown('**Unit 4**'), parse_markdown('**Past**')]); b.bold, b.has_styles()
        (True, False)
        """
        from .richtext import Span, ranges_from_spans, to_plain, uniform_style
        if len(self.lines) != len(self.text):
            return
        pos, matched = 0, {}
        for i, t in enumerate(self.text):
            for j in range(pos, len(rows)):
                if to_plain(rows[j]) == t and t:
                    matched[i], pos = rows[j], j + 1
                    break
        if not matched:
            return
        uni = uniform_style([sp for i, t in enumerate(self.text) if t.strip()
                             for sp in (matched.get(i) or [Span(t)])])
        if uni is not None and not uni.plain and not (uni.underline or uni.strike or uni.script or uni.color):
            self.bold, self.italic = self.bold or uni.bold, self.italic or uni.italic
            matched = {}
        for i, ln in enumerate(self.lines):
            ln.styles = ranges_from_spans(matched[i]) if i in matched else []

    @property
    def plain_translation(self) -> str:
        """The translation without markup (measuring, checks)."""
        if self.markup != 'md' or not self.translation:
            return self.translation
        from .richtext import to_plain
        return to_plain(self.translation)

    def translation_spans(self):
        from .richtext import Span, parse_markdown
        if self.markup == 'md':
            return parse_markdown(self.translation)
        return [Span(self.translation)] if self.translation else []

    def _joined_chars(self):
        from .richtext import PLAIN
        if self.is_word_list():
            # a table cell listing one word per line ("I / she / they") is a list, not a
            # phrase; sent whole with " / " (one word alone lost its sense: "saw" -> "cái cưa")
            # and split back into lines by split_word_list()
            return [(c, PLAIN) for c in ' / '.join(t.strip() for t in self.text if t.strip())]
        chars: List = []   # (char, style) of the joined text
        out = ''
        lens = [self._line_len(i) for i in range(len(self.text))]
        longest = max((v for v in lens if v), default=0)
        prev = None

        def line_chars(i):
            raw = self.text[i]
            lead = len(raw) - len(raw.lstrip())
            cs = [(c, sp.style) for sp in self.line_spans(i) for c in sp.text]
            return cs[lead:lead + len(raw.strip())]

        def sep(ch):
            a = chars[-1][1] if chars else PLAIN
            b = lc[0][1] if lc else PLAIN
            return [(ch, a if a == b else PLAIN)]

        for i, t in enumerate(self.text):
            t = t.strip()
            if not t:
                continue
            lc = line_chars(i)
            if not out:
                out = t
                chars = list(lc)
            elif re.search(r'[A-Za-zÀ-ỹ]-$', out) and t[:1].islower():
                # re-join a word hyphenated at the line end; a figure label breaks at the hyphen
                # of a compound ("Coracoid process- / scapula" is "process-scapula", not
                # "processscapula"), as does a join that would triple a letter
                tripled = out[-3:-1] == out[-2] * 2 or (out[-2] == t[0] and t[:2] == t[0] * 2) \
                    or out[-2] == t[0] == t[1:2]
                left = re.search(r'([A-Za-zÀ-ỹ]+)-$', out).group(1)
                compound = self.source == 'image' and len(left) >= 5 and len(re.match(r'[a-zà-ỹ]*', t).group()) >= 4
                if compound or tripled:
                    out, chars = out + t, chars + lc
                else:
                    out, chars = out[:-1] + t, chars[:-1] + lc
            elif self._broken_on_purpose(out, t, lens[prev] if prev is not None else None, lens[i], longest):
                out += '\n' + t
                chars = chars + sep('\n') + lc
            else:
                out += ' ' + t
                chars = chars + sep(' ') + lc
            prev = i
        if len(chars) != len(out):   # never: styles and text out of step -> plain
            chars = [(c, PLAIN) for c in out]
        return chars

    def is_word_list(self) -> bool:
        """A table cell of one word per line ("enjoyed / saw / went").

        >>> b = PdfTextBlock([0, 0, 50, 40], role='table_cell', text=['enjoyed', 'saw', 'went'])
        >>> b.is_word_list(), b.translation_input(), b.split_word_list('đã thưởng thức / đã thấy / đã đi')
        (True, 'enjoyed / saw / went', 'đã thưởng thức\\nđã thấy\\nđã đi')
        >>> b.split_word_list('đã thưởng thức, đã thấy / đã đi')   # pieces lost: left as is
        'đã thưởng thức, đã thấy / đã đi'
        """
        words = [t.split() for t in self.text if t.strip()]
        return self.role == 'table_cell' and len(words) >= 2 and all(len(w) == 1 and '/' not in w[0] for w in words)

    def split_word_list(self, translation: str) -> str:
        parts = [p.strip() for p in (translation or '').split('/')]
        n = sum(1 for t in self.text if t.strip())
        return '\n'.join(parts) if len(parts) == n and all(parts) else translation

    def _broken_on_purpose(self, before: str, t: str, prev_len, cur_len, longest) -> bool:
        # a speaker's turn ("You ask: ..." / "She says: ...", "A: ..." / "B: ..."): its own line
        if re.match(r"(?:(?:[A-Z][a-z]+|[A-Z][a-z]+ [a-z]+) (?:asks?|says?|said|answers?|repl(?:y|ies|ied)|thinks?)"
                    r"|[ABQ]):", t):
            return True
        if not prev_len or not cur_len or not longest:
            return False
        # "lt" is how OCR reads a sentence-initial "It"
        if not re.search(r'[.!?:]["\'’”)]?$', before) or not re.match(r'["\'‘“(]?([A-ZÀ-Ỹ0-9]|l[t\'])', t):
            return False
        if prev_len < 0.75 * longest:
            return True
        first = t.split()[0]
        word = cur_len * len(first) / max(1, len(t))   # its width, from the line it starts
        return prev_len + 0.3 * self.font_size + word <= longest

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


def join_broken_labels(blocks: List[PdfTextBlock], vocab=frozenset()) -> int:
    """A scan's OCR layer starts each line of a label with a capital ("Medial circorn" /
    "Ilex femoral" / "artery"), so a label can come out as two blocks. A figure label whose
    last word is a lower-case fragment no text of the document uses (``vocab``, lower case)
    takes the label right below it (left edges aligned, at most ~0.7 line apart). Returns the
    number joined.

    >>> L = lambda y, t: LineInfo(bbox=[88, y, 120, y + 5], baseline=y + 4, text=t)
    >>> mk = lambda ls: PdfTextBlock([88, ls[0].bbox[1], 120, ls[-1].bbox[3]], source='pdf_hidden',
    ...                              lines=ls, text=[l.text for l in ls], role='figure_label')
    >>> bs = [mk([L(369, 'Medial circorn')]), mk([L(376, 'Ilex femoral'), L(382, 'artery')]),
    ...       mk([L(395, 'Femoral artery')])]
    >>> join_broken_labels(bs, {'medial', 'femoral', 'artery'}), [b.text for b in bs]
    (1, [['Medial circorn', 'Ilex femoral', 'artery'], ['Femoral artery']])

    A whole word ends a label: "Medial" + "Femoral artery" stay apart.

    >>> bs = [mk([L(369, 'Medial')]), mk([L(376, 'Femoral artery')])]
    >>> join_broken_labels(bs, {'medial', 'femoral', 'artery'})
    0
    """
    n = 0
    labels = [b for b in blocks if b.role == 'figure_label' and b.source == 'pdf_hidden'
              and not b.angle and b.direction == 'h' and b.text]
    gone = set()
    for a in sorted(labels, key=lambda b: (b.y0, b.x0)):
        if id(a) in gone:
            continue
        while True:
            words = a.text[-1].split()
            last = words[-1] if words else ''
            if not (len(last) >= 3 and last.isalpha() and last[0].islower() and last.lower() not in vocab):
                break
            h = (a.lines[-1].bbox[3] - a.lines[-1].bbox[1]) if a.lines else a.height
            below = [b for b in labels if id(b) not in gone and b is not a
                     and -0.2 * h <= b.y0 - a.y1 <= 0.7 * h and abs(b.x0 - a.x0) <= h
                     and b.text[0][:1].isalpha()]
            if len(below) != 1:
                break
            b = below[0]
            a.lines = list(a.lines) + list(b.lines)
            a.text = list(a.text) + list(b.text)
            a.xyxy = [min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)]
            a.orig_xyxy = list(a.xyxy)
            gone.add(id(b))
            n += 1
    if gone:
        blocks[:] = [b for b in blocks if id(b) not in gone]
    return n


def harmonize_label_sizes(blocks: List[PdfTextBlock], tol: float = 0.5, scans: Sequence = ()) -> None:
    """Labels OCR'd from one figure share a size: OCR estimates it per label from the ink
    (7.5 to 9.7 pt for the labels of one heart drawing), so labels within ``tol`` of the
    figure's median take the median. Needs three labels or more; others keep theirs.

    >>> mk = lambda fs: PdfTextBlock([0, 0, 9, 9], source='image', font_size=fs, image_ref={'page': 0, 'xref': 7})
    >>> bs = [mk(8.33), mk(7.53), mk(9.68), mk(8.6), mk(14.0)]
    >>> harmonize_label_sizes(bs); [b.font_size for b in bs]
    [8.465, 8.465, 8.465, 8.465, 14.0]

    Bold / italic follow the majority of the figure's labels:

    >>> bs = [mk(5.0) for _ in range(12)]
    >>> for b in bs[:3]: b.bold = True
    >>> harmonize_label_sizes(bs); sum(b.bold for b in bs)
    0

    On a scan (`scans`: xrefs of images covering the page) only MinerU's figure labels
    are a figure's labels; other raster text is bubbles, badges, signs of any size:

    >>> bs = [mk(8.33), mk(7.53), mk(15.9)]
    >>> harmonize_label_sizes(bs, scans={7}); [b.font_size for b in bs]
    [8.33, 7.53, 15.9]
    """
    groups: Dict[Tuple, List[PdfTextBlock]] = {}
    for b in blocks:
        label = b.role == 'figure_label' or (b.source == 'image' and (b.image_ref or {}).get('xref') not in scans)
        if label and b.image_ref and not b.locked and b.font_size > 0:
            groups.setdefault((b.image_ref.get('page'), b.image_ref.get('xref'), b.image_ref.get('occurrence', 0)),
                              []).append(b)
    for g in groups.values():
        if len(g) < 3:
            continue
        # one style for the labels of a figure: an OCR layer calls a third of them bold
        for attr in ('bold', 'italic'):
            on = sum(1 for b in g if getattr(b, attr))
            for b in g:   # the majority ("5 of 16 bold" was an OCR layer's noise)
                setattr(b, attr, on * 2 > len(g))
        sizes = sorted(b.font_size for b in g)
        mid = sizes[len(sizes) // 2] if len(sizes) % 2 else (sizes[len(sizes) // 2 - 1] + sizes[len(sizes) // 2]) / 2
        close = [b for b in g if abs(b.font_size - mid) <= tol * mid]
        if len(close) < 3:
            continue
        cs = sorted(b.font_size for b in close)
        m = cs[len(cs) // 2] if len(cs) % 2 else (cs[len(cs) // 2 - 1] + cs[len(cs) // 2]) / 2
        for b in close:
            b.font_size = round(m, 3)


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
            # MinerU's own OCR lines of a scan without a text layer are exact too: a raster
            # box over two of them ("2 When was ..." + "How are ...") is the same text
            rows, cols = _text_layer_cover(nb.xyxy, out, with_mineru=nb.det_model != 'mineru')
            dup = rows >= 0.6 and cols >= 0.6
            if dup and not nb.has_text():
                # a speech bubble whose second line the OCR layer lost ("We have no record of
                # a" / "reservation in your name."): the rows nobody read stay, as a box of their own
                band = _uncovered_band(nb, out, with_mineru=nb.det_model != 'mineru')
                if band is not None:
                    nb.xyxy = band
                    nb.orig_xyxy = list(band)
                    nb.lines = [ln for ln in nb.lines if band[1] <= (ln.bbox[1] + ln.bbox[3]) / 2 <= band[3]]
                    nb.text = [''] * len(nb.lines)
                    dup = False
        if not dup:
            out.append(nb)
    return sort_blocks(out)


def _uncovered_band(nb: PdfTextBlock, blocks, with_mineru: bool = False) -> Optional[List[float]]:
    """The top or bottom band of raster box ``nb`` that no text-layer block overlapping it
    reaches (each padded by a quarter of its font size), when at least ~0.8 line tall; else None.

    >>> line1 = PdfTextBlock([185, 356, 313, 372], source='pdf_hidden', font_size=13.3)
    >>> ctd = PdfTextBlock([180, 354, 318, 392], source='image', det_model='ctd')
    >>> [round(v) for v in _uncovered_band(ctd, [line1])]
    [180, 375, 318, 392]
    >>> _uncovered_band(PdfTextBlock([180, 354, 318, 376], source='image'), [line1]) is None
    True
    """
    x0, y0, x1, y1 = nb.xyxy
    tops, bots, sizes = [], [], []
    for b in blocks:
        if b.source not in ('pdf_text', 'pdf_hidden') and not (with_mineru and b.det_model == 'mineru'):
            continue
        if intersection_area(b.xyxy, nb.xyxy) <= 0:
            continue
        p = 0.25 * float(b.font_size or 0)
        tops.append(b.xyxy[1] - p)
        bots.append(b.xyxy[3] + p)
        sizes.append(float(b.font_size or 0))
    if not sizes:
        return None
    need = 0.8 * max(sizes)
    lo, hi = min(tops), max(bots)
    if y1 - hi >= need:
        return [x0, max(y0, hi), x1, y1]
    if lo - y0 >= need:
        return [x0, y0, x1, min(y1, lo)]
    return None


def _text_layer_cover(box, blocks, n: int = 32, with_mineru: bool = False):
    """(rows, cols): share of ``box``'s rows / columns (n samples each) that some text-layer
    block, padded by half its font size and clipped to ``box``, reaches.

    >>> tl = [PdfTextBlock([0, 0, 90, 12], source='pdf_hidden', font_size=12),
    ...       PdfTextBlock([0, 19, 40, 31], source='pdf_hidden', font_size=12)]
    >>> [round(v, 2) for v in _text_layer_cover([0, 0, 100, 31], tl)]
    [1.0, 0.97]
    """
    pads = []
    for b in blocks:
        if b.source not in ('pdf_text', 'pdf_hidden') and not (with_mineru and b.det_model == 'mineru'):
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
