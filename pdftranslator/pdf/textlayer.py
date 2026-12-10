"""Text-layer extraction shared by the ``pdftextlayer`` and ``mineru`` detectors (spec 5.2-5.3).

Visible text -> ``source='pdf_text'``; invisible text (render mode 3, span alpha == 0)
-> ``source='pdf_hidden'`` attached to the image it lies on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import median
from typing import List, Optional, Sequence, Tuple

import pymupdf as fitz

from pdftranslator.utils.textblock import LineInfo, PdfTextBlock, intersection_area, normalize_text

from .document import ImageInfo
from .rotation import angle_from_dir, from_frame, point_to_frame, to_frame


@dataclass
class RawLine:
    bbox: List[float]       # in the frame of ``angle`` (== page space when angle is 0)
    baseline: float         # frame y of the baseline ('v': x of the glyph origin)
    text: str
    size: float
    color: List[int]
    font: str
    bold: bool
    italic: bool
    hidden: bool
    direction: str  # 'h' | 'v' (CJK vertical writing, wmode 1)
    image_idx: Optional[int] = None
    used: bool = False
    angle: int = 0                      # text direction in page space (pdf/rotation.py)
    cbbox: Optional[List[float]] = None  # page-space bbox
    page_wh: Tuple[float, float] = (0.0, 0.0)
    bullet: bool = False                 # row started with a (dropped) bullet glyph
    col_start: bool = False              # starts a second column of numbered items
    cell: bool = False                   # one piece of a word bank row (never merged)

    def __post_init__(self):
        if self.cbbox is None:
            self.cbbox = list(self.bbox)

    # page-space centre (layout boxes and user rectangles are in page space)
    @property
    def cx(self) -> float: return (self.cbbox[0] + self.cbbox[2]) / 2
    @property
    def cy(self) -> float: return (self.cbbox[1] + self.cbbox[3]) / 2


def _int2rgb(c: int) -> List[int]:
    return [(c >> 16) & 255, (c >> 8) & 255, c & 255]


def _letters(t: str) -> int:
    """Letters and digits ("£100." carries the size of its line, its dotted blank does not)."""
    return sum(c.isalnum() for c in t)


def _weighted_median(pairs) -> Optional[float]:
    """Median of values weighted by counts: [(value, weight)]; None if no weight."""
    pairs = sorted((v, w) for v, w in pairs if w > 0)
    total = sum(w for _, w in pairs)
    if not total:
        return None
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2:
            return float(v)
    return float(pairs[-1][0])


def _style(items) -> Tuple[bool, bool, float]:
    """Bold, italic and font size of a run of text pieces ``[(text, bold, italic, size)]``,
    decided by the letters they carry: a sentence with two bold words is not bold, and
    dotted blanks or OCR'd handwriting (no / few letters, other sizes) do not set its size.
    The piece with the most characters used to decide, and in an OCR layer split word by
    word that is often the one bold word. A block is drawn in one style, so a line only half
    bold ("go → **went**") is drawn regular: bold needs more than 70% of the letters.

    >>> _style([('We ', False, False, 13.3), ('invited ', True, False, 13.7), ('them to our party ', False, False, 13.3)])
    (False, False, 13.3)
    >>> _style([('go ', False, False, 13.6), ('~ ', False, False, 12.9), ('went', True, False, 14.1)])[0]
    False
    >>> _style([('Past ', True, False, 14.0), ('simple', True, False, 14.0), ('(I did)', False, False, 14.0)])
    (True, False, 14.0)
    >>> _style([('They ', False, False, 14.0), ('.... .. ....... ..........', False, False, 9.0), ('very heavy.', False, False, 14.0)])
    (False, False, 14.0)
    """
    n = [_letters(t) for t, *_ in items]
    total = sum(n)
    if not total:
        n = [len(t.strip()) for t, *_ in items]
        total = sum(n) or 1
    bold = sum(k for k, (_, b, _, _) in zip(n, items) if b) * 10 > total * 7
    italic = sum(k for k, (_, _, i, _) in zip(n, items) if i) * 10 > total * 7
    size = _weighted_median((s, k) for k, (_, _, _, s) in zip(n, items))
    return bold, italic, size if size is not None else float(median(s for *_, s in items))


_OCR_BULLET_TOKEN = None


def _strip_inline_bullets(out: List[RawLine], bullet_cols: List[Tuple[float, float]]) -> None:
    """An OCR layer that put the drawn round bullet in the same word as the text ("C) I went",
    "C Cathy loves running") - the token is dropped when it sits in a bullet column of the
    page (where other rows have a lone bullet glyph). ``bullet_cols``: (bullet x0, text x0).

    >>> mk = lambda x0, t: RawLine([x0, 0, x0 + 200, 14], 11, t, 13, [0, 0, 0], 'f', False, False, True, 'h')
    >>> rows = [mk(327, 'C) I went to the cinema.'), mk(140, 'C) is the answer.'), mk(327, 'Canada is big.')]
    >>> _strip_inline_bullets(rows, [(327, 355)])
    >>> [(r.text, r.bbox[0], r.bullet) for r in rows]
    [('I went to the cinema.', 355, True), ('C) is the answer.', 140, False), ('Canada is big.', 327, False)]
    """
    import re
    global _OCR_BULLET_TOKEN
    if _OCR_BULLET_TOKEN is None:
        _OCR_BULLET_TOKEN = re.compile(r'^(?:[0oOCcQ~]\)?|[' + re.escape(''.join(sorted(BULLET_GLYPHS))) + r'])\s+(?=\S)')
    if not bullet_cols:
        return
    for rl in out:
        if not rl.hidden or rl.direction != 'h' or rl.angle or rl.bullet:
            continue
        m = _OCR_BULLET_TOKEN.match(rl.text)
        if not m:
            continue
        col = min(bullet_cols, key=lambda c: abs(c[0] - rl.bbox[0]))
        if abs(col[0] - rl.bbox[0]) > 0.5 * rl.size or col[1] >= rl.bbox[2]:
            continue
        rl.text = rl.text[m.end():]
        rl.bbox[0] = col[1]
        rl.cbbox[0] = col[1]
        rl.bullet = True


_NUM_START = None


def _ocr_box_bullet(t: str, a: dict, b: dict) -> bool:
    """A drawn square bullet an OCR layer read as a short symbol token (":J", "'=", "=",
    "=·") in front of the text: punctuation-like, and much larger or taller than the text
    after it (its box reaches up over the line above).

    >>> s = lambda t, size, bb: {'text': t, 'size': size, 'bbox': bb}
    >>> _ocr_box_bullet('=', s('= ', 41.9, [136, 448, 172, 505]), s("I've ", 15.0, [164, 477, 187, 497]))
    True
    >>> _ocr_box_bullet(':J', s(':J ', 19.0, [137, 132, 157, 156]), s('We ', 15.0, [163, 135, 186, 155]))
    True
    >>> _ocr_box_bullet('=', s('= ', 15.0, [100, 0, 108, 20]), s('5', 15.0, [112, 0, 120, 20]))
    False
    """
    if not t or len(t) > 2 or not any(c in "=:;'·.~-_|[]{}()" for c in t) or sum(c.isalnum() for c in t) > 1:
        return False
    ha, hb = a['bbox'][3] - a['bbox'][1], b['bbox'][3] - b['bbox'][1]
    return a['size'] >= 1.2 * b['size'] or ha >= 1.3 * hb


def _column_starts(entries) -> set:
    """(entry, span) indices where a second column of numbered items starts on a row: a span
    that begins with a 1-2 digit number, has text to its left on the same row, and lines up
    (same x) with another such span on a nearby row whose number is one more or less
    ("7 .... at 5 o'clock." over "8 .... tired when"). ``entries``: (spans, direction, angle).

    >>> sp = lambda x0, y, t: {'bbox': (x0, y, x0 + 8 * len(t), y + 14), 'text': t, 'size': 13}
    >>> rows = [([sp(104, 0, '1 '), sp(120, 0, 'at 7. '), sp(417, 0, '7 '), sp(430, 0, 'at 5.')], 'h', 0),
    ...         ([sp(104, 20, '2 She '), sp(160, 20, 'tired. ')], 'h', 0), ([sp(417, 20, '8 home.')], 'h', 0),
    ...         ([sp(104, 40, 'I have '), sp(160, 40, '3 cats.')], 'h', 0)]
    >>> sorted(_column_starts(rows))
    [(0, 2), (2, 0)]
    """
    import re
    global _NUM_START
    if _NUM_START is None:
        _NUM_START = re.compile(r'^(\d{1,2})[.)]?(?:\s|$)')
    rows, cands = [], []
    for ei, (g, dr, an) in enumerate(entries):
        if dr != 'h' or an:
            continue
        ne = [k for k, s in enumerate(g) if s.get('text', '').strip()]
        if not ne:
            continue
        rows.append((ei, min(g[k]['bbox'][0] for k in ne), max(g[k]['bbox'][2] for k in ne),
                     min(g[k]['bbox'][1] for k in ne), max(g[k]['bbox'][3] for k in ne)))
        for k in ne:
            m = _NUM_START.match(g[k]['text'].lstrip())
            if m:
                b = g[k]['bbox']
                cands.append((float(b[0]), (b[1] + b[3]) / 2, float(g[k].get('size', 10)), int(m.group(1)), ei, k,
                              k != ne[0], b[1], b[3]))

    def text_left(c) -> bool:
        x0, _, _, _, ei, _, inner, y0, y1 = c
        if inner:
            return True
        h = y1 - y0
        return any(e != ei and r1 < x0 - 1 and min(b1, y1) - max(b0, y0) > 0.5 * min(h, b1 - b0)
                   for e, r0, r1, b0, b1 in rows)
    cands = sorted((c for c in cands if text_left(c)), key=lambda c: c[0])
    out = set()
    i = 0
    while i < len(cands):
        j = i + 1
        while j < len(cands) and cands[j][0] - cands[j - 1][0] <= 0.7 * cands[j][2]:
            j += 1
        col = sorted(cands[i:j], key=lambda c: c[1])
        for a, b in zip(col, col[1:]):
            near = b[1] - a[1] <= 4 * max(a[2], b[2])
            if near and abs(b[3] - a[3]) == 1:
                out.update({(a[4], a[5]), (b[4], b[5])})
        i = j
    return out


def _word_bank_cuts(pieces: List[Tuple[float, float, str, float]]) -> List[int]:
    """Indices of ``pieces`` ((x0, x1, text, size) of one row, left to right) that start a
    cell of a word bank / unruled table row: at least three short pieces (1-2 words) all set
    a font size or more apart ("buy   catch   cost   fall"). Word gaps of ordinary text are
    a third of that.

    >>> sp = lambda x0, t: (x0, x0 + 7 * len(t), t + ' ', 14)
    >>> _word_bank_cuts([sp(0, 'buy'), sp(40, 'catch'), sp(100, 'cost'), sp(150, 'fall')])
    [1, 2, 3]
    >>> _word_bank_cuts([sp(0, 'we'), sp(25, 'will'), sp(60, 'buy'), sp(100, 'cost'), sp(150, 'fall')])
    []
    """
    ne = [k for k, p in enumerate(pieces) if p[2].strip()]
    if len(ne) < 3:
        return []
    size = median(float(pieces[k][3]) for k in ne)
    cuts, words = [], len(pieces[ne[0]][2].split())
    for a, b in zip(ne, ne[1:]):
        if pieces[b][0] - pieces[a][1] >= size:
            if words > 2:
                return []
            cuts.append(b)
            words = 0
        words += len(pieces[b][2].split())
    if words > 2 or len(cuts) < 2:
        return []
    return cuts


def _join_split_rows(lines: List[RawLine]) -> List[RawLine]:
    """Join two pieces of one row that an OCR layer stored as two lines with an ordinary word
    gap between them ("... used in news reports." + "For example, in a report ..."): apart,
    the second piece was grouped with the column below it. Pieces of a word bank, a second
    column of numbered items or a lone bullet are not joined.

    >>> mk = lambda x0, x1, t: RawLine([x0, 654, x1, 673], 668, t, 14.3, [0, 0, 0], '', False, False, True, 'h')
    >>> [l.text for l in _join_split_rows([mk(127, 426, 'used in news reports.'), mk(432, 700, 'For example:')])]
    ['used in news reports. For example:']
    >>> len(_join_split_rows([mk(127, 403, 'a secret tunnel'), mk(451, 695, 'or There is')]))
    2
    """
    hs = sorted((l for l in lines if l.direction == 'h' and not l.angle), key=lambda l: (l.bbox[1], l.bbox[0]))
    gone = set()
    for i, a in enumerate(hs):
        if id(a) in gone:
            continue
        while True:
            nxt = None
            for b in hs[i + 1:]:
                if id(b) in gone or b.hidden != a.hidden or b.cell or a.cell or b.col_start:
                    continue
                s = max(a.size, b.size)
                h = min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])
                if (abs(a.size - b.size) <= 0.15 * s and -0.2 * s <= b.bbox[0] - a.bbox[2] <= 0.5 * s
                        and min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]) > 0.7 * h
                        and len(a.text.strip()) > 1 and len(b.text.strip()) > 1):
                    nxt = b
                    break
            if nxt is None:
                break
            gone.add(id(nxt))
            bold, italic, size = _style([(a.text, a.bold, a.italic, a.size), (nxt.text, nxt.bold, nxt.italic, nxt.size)])
            a.text = a.text + ' ' + nxt.text
            a.bbox = [a.bbox[0], min(a.bbox[1], nxt.bbox[1]), nxt.bbox[2], max(a.bbox[3], nxt.bbox[3])]
            a.cbbox = [min(a.cbbox[0], nxt.cbbox[0]), min(a.cbbox[1], nxt.cbbox[1]),
                       max(a.cbbox[2], nxt.cbbox[2]), max(a.cbbox[3], nxt.cbbox[3])]
            a.bold, a.italic, a.size = bold, italic, size
    return [l for l in lines if id(l) not in gone]


def split_columns(lines: List[RawLine]) -> List[List[RawLine]]:
    """A group whose rows hold two columns of numbered items -> one group per column."""
    xs = sorted(l.bbox[0] for l in lines if l.col_start)
    if not xs:
        return [lines]
    cols: List[float] = []
    for x in xs:
        if not cols or x - cols[-1] > 20:
            cols.append(x)
    parts: List[List[RawLine]] = [[] for _ in range(len(cols) + 1)]
    for l in lines:
        idx = 0
        for j, x in enumerate(cols):
            if l.bbox[0] >= x - 0.5 * l.size:
                idx = j + 1
        parts[idx].append(l)
    return [p for p in parts if p]


def row_items(group: List[RawLine], numbered: bool = True) -> List[List[RawLine]]:
    """Rows of a layout group -> list items (one per bullet / number), column by column."""
    out: List[List[RawLine]] = []
    for col in split_columns(group):
        rows = merge_rows(col)
        for item in split_at_bullets(mark_numbered(rows) if numbered else rows):
            out.extend(split_at_indent(item))
    return out


_ENTRY_END = re.compile(r'(?:[.?!…)\'"’”]|\.\.\.)\s*$')


def split_at_indent(lines: List[RawLine]) -> List[List[RawLine]]:
    """A scan's grammar box ("afraid / frightened OF ..." over an indented example "'Are you
    afraid of spiders?'" whose checkbox the OCR layer lost) -> one group per entry: a line
    that starts more than a font size left or right of the line above, after a line that
    ended an entry (sentence end, "...", closing quote/bracket), starts a new group. Scan
    (hidden) lines only; a wrapped line (no entry end above) stays with its group.

    >>> mk = lambda x, y, t: RawLine([x, y, 400, y + 14], y + 11, t, 13, [0, 0, 0], 'f', False, False, True, 'h')
    >>> ls = [mk(105, 0, 'afraid / frightened OF ...'), mk(143, 17, "'Are you afraid of spiders?'"),
    ...       mk(105, 34, 'fond / proud OF ...'), mk(143, 51, 'Why are you always so jealous'),
    ...       mk(143, 68, 'of other people?')]
    >>> [[l.text for l in g] for g in split_at_indent(ls)]
    [['afraid / frightened OF ...'], ["'Are you afraid of spiders?'"], ['fond / proud OF ...'], ['Why are you always so jealous', 'of other people?']]
    """
    if len(lines) < 2 or lines[0].direction != 'h' or not all(l.hidden for l in lines):
        return [lines]
    groups: List[List[RawLine]] = [[lines[0]]]
    for ln in lines[1:]:
        prev = groups[-1][-1]
        # (a head word line "similar TO ..." starts an entry wherever it starts)
        head = re.search(r'(?:\.\s*){3}$|…$', ln.text.strip()) is not None
        if (abs(ln.bbox[0] - prev.bbox[0]) > 1.0 * ln.size or head) and _ENTRY_END.search(prev.text):
            groups.append([ln])
        else:
            groups[-1].append(ln)
    return groups


_NOISE = re.compile(r'[il1|!•·.,:;~\-_^\'"]{3,}')


def _drop_lead_noise(spans: List[dict]) -> List[dict]:
    """A scan's OCR layer reads a drawn badge in front of a heading ("30.4" in a dark oval) as
    noise glued to the line: "~-., Write sentences..." / "ililliiii• Read the...". The noise
    words go, so the line - and the box erased and drawn over - starts at the heading itself.
    An arrow read as "~" on a word ("~Additional exercises") is not noise.

    >>> sp = lambda t, x: {'text': t + ' ', 'bbox': [x, 0, x + 10, 10]}
    >>> [s['text'] for s in _drop_lead_noise([sp('~-.,', 48), sp('Write', 100), sp('sentences', 130)])]
    ['Write ', 'sentences ']
    >>> [s['text'] for s in _drop_lead_noise([sp('ililliiii•', 60), sp('Read', 100)])]
    ['Read ']
    >>> [s['text'] for s in _drop_lead_noise([sp('~Additional', 48), sp('exercises', 100)])]
    ['~Additional ', 'exercises ']
    >>> [s['text'] for s in _drop_lead_noise([sp('...', 48), sp('later.', 100)])]
    ['... ', 'later. ']
    >>> [s['text'] for s in _drop_lead_noise([sp('liillliil', 60), sp('Complete', 102)])]
    ['Complete ']
    >>> tall = {'text': 'W ', 'bbox': [132, 575, 161, 608]}
    >>> [s['text'] for s in _drop_lead_noise([tall, {'text': '(Why ', 'bbox': [162, 588, 201, 604]}])]
    ['(Why ']

    A check box read as "CJ" / "()" in front of an example; a capital "A" / "I" is a word:

    >>> box = lambda t: {'text': t + ' ', 'bbox': [137, 829, 153, 854]}
    >>> ex = lambda t: {'text': t + ' ', 'bbox': [163, 834, 232, 853]}
    >>> [s['text'] for s in _drop_lead_noise([box('CJ'), ex('We stayed')])]
    ['We stayed ']
    >>> [s['text'] for s in _drop_lead_noise([{'text': '() ', 'bbox': [135, 140, 155, 159]}, ex("'Are you")])]
    ["'Are you "]
    >>> [s['text'] for s in _drop_lead_noise([box('A'), ex('Man')])], [s['text'] for s in _drop_lead_noise([box('T'), ex('he')])]
    (['A ', 'Man '], ['T ', 'he '])

    The rounded end of a heading's ribbon read as "<"; "< 5 mm" stays:

    >>> [s['text'] for s in _drop_lead_noise([sp('<', 74), sp('Reported', 90), sp('speech', 150)])]
    ['Reported ', 'speech ']
    >>> [s['text'] for s in _drop_lead_noise([sp('<', 74), sp('5', 90), sp('mm', 110)])]
    ['< ', '5 ', 'mm ']
    """
    from pdftranslator.utils.ocrfix import garbage_token
    lead = [i for i, s in enumerate(spans) if s.get('text', '').strip()]
    k = 0
    while k < len(lead) - 1:
        t = spans[lead[k]]['text'].strip()
        if re.fullmatch(r'\.{2,}|…', t) or re.match(r'~[A-Z][a-z]', t):
            break  # a blank ("....") or an arrow on a word
        a, b = spans[lead[k]]['bbox'], spans[lead[k + 1]]['bbox']
        # a boxed number read as one tall capital ("W (Why are you..." for the "3" box)
        tall = len(t) <= 2 and t.isupper() and (a[3] - a[1]) >= 1.8 * (b[3] - b[1])
        # the check box of an example read as a letter or two a little taller than the text
        # ("CJ We stayed...", "U I think...", "C' Who was...") or as empty brackets ("()")
        nx = spans[lead[k + 1]]['text'].lstrip()[:1]
        tall = tall or re.fullmatch(r'[(\[{]\s*[)\]}]', t) is not None or (
            len(t) <= 2 and t not in ('I', 'A', 'a') and not t.isdigit() and re.fullmatch(r"[A-Za-z][A-Za-z'’]?", t)
            and (a[3] - a[1]) >= 1.15 * (b[3] - b[1]) and (nx.isupper() or nx in '\'"‘“'))
        # the rounded end of a heading's ribbon read as "<" ("< Reported speech")
        edge = t in ('<', '‹', '«', '(', '[', '|') and nx.isupper() and a[2] <= b[0]
        if not (tall or edge or (_NOISE.fullmatch(t) and not t.isalpha())
                or (t.isalpha() and len(t) >= 5 and set(t) <= set('ilI1'))
                or (garbage_token(t) and not any(c.isalpha() for c in t.strip('~^')))):
            break
        k += 1
    if k == 0:
        return spans
    nxt = spans[lead[k]]['text'].strip()[:1]
    return spans[lead[k]:] if nxt.isalnum() or nxt in '\'"‘“(' else spans


def _drop_mark_fragments(lines: List[RawLine]) -> List[RawLine]:
    """A scan's OCR layer can read the tone marks above a big bold line as tiny text of their
    own ("1 •", "* * A", "Ấ", "•/" over "Những người tham gia biên soạn..."): each became a box
    over an accent. Hidden fragments of at most 3 letters/digits, under 0.65x the size of a
    hidden line they sit on (mostly inside it) are dropped. Visible text is never touched.

    >>> from types import SimpleNamespace as L
    >>> title = L(hidden=True, direction='h', angle=0, size=13.0, text='Những ngưòi tham gia', bbox=[103, 56.6, 430, 71])
    >>> marks = [L(hidden=True, direction='h', angle=0, size=5.6, text=t, bbox=[x, 56.0, x + 10, 62.1])
    ...          for t, x in (('1 •', 171), ('* * A', 241), ('•/ *', 349))]
    >>> [l.text for l in _drop_mark_fragments([title] + marks)]
    ['Những ngưòi tham gia']
    >>> caption = L(hidden=True, direction='h', angle=0, size=5.6, text='Hình 1', bbox=[120, 80, 150, 86])
    >>> word = L(hidden=True, direction='h', angle=0, size=5.6, text='động', bbox=[200, 56, 215, 62])
    >>> [l.text for l in _drop_mark_fragments([title, caption, word])]
    ['Những ngưòi tham gia', 'Hình 1', 'động']
    >>> dot = L(hidden=True, direction='h', angle=0, size=56.0, text='•', bbox=[268, 874, 301, 949])
    >>> now = L(hidden=True, direction='h', angle=0, size=14.7, text='now', bbox=[270, 900, 300, 915])
    >>> [l.text for l in _drop_mark_fragments([dot, now])]
    ['•', 'now']
    """
    def inside(f, big) -> bool:
        fb, bb = f.bbox, big.bbox
        h = max(fb[3] - fb[1], 1e-6)
        oy = min(fb[3], bb[3]) - max(fb[1], bb[1])
        cx = (fb[0] + fb[2]) / 2
        return oy >= 0.5 * h and bb[0] <= cx <= bb[2]

    # the line under the fragment must be real text: a giant OCR'd glyph ("•" at 56 pt over a
    # picture) must not swallow real small words next to it ("now", "TOM")
    bigs = [l for l in lines if l.hidden and l.direction == 'h' and not l.angle
            and sum(c.isalnum() for c in l.text) >= 4]
    out = []
    for l in lines:
        if l.hidden and l.direction == 'h' and not l.angle \
                and sum(c.isalnum() for c in l.text) <= 3 \
                and any(b is not l and l.size < 0.65 * b.size and inside(l, b) for b in bigs):
            continue
        out.append(l)
    return out


def extract_lines(page: fitz.Page, images: Sequence[ImageInfo] = (), text_dict: Optional[dict] = None) -> List[RawLine]:
    """``text_dict``: the page's ``get_text('dict')`` from the PDF cache (pdf/cache.py), read
    from the page when None."""
    flags = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_MEDIABOX_CLIP
    d = text_dict if text_dict is not None else page.get_text('dict', flags=flags)
    out: List[RawLine] = []
    bullet_cols: List[Tuple[float, float]] = []   # (bullet x0, text x0) of rows with a bullet
    ur = (page.rect * page.derotation_matrix).normalize()
    W, H = float(ur.width), float(ur.height)
    entries: List[Tuple[List[dict], str, int]] = []
    for b in d.get('blocks', []):
        if b.get('type') != 0:
            continue
        for ln in b.get('lines', []):
            dx, dy = ln.get('dir', (1, 0))
            angle = 0
            if int(ln.get('wmode', 0)) == 1 and abs(dx) < 1e-3:
                direction = 'v'
            else:
                a = angle_from_dir(dx, dy)
                if a is None:
                    continue  # skewed text is out of scope (spec: only straight h/v)
                direction, angle = 'h', a
            # split a line where visibility changes so each RawLine is homogeneous
            groups: List[List[dict]] = []
            for sp in ln.get('spans', []):
                if not sp.get('text', '').strip():
                    if groups:
                        groups[-1].append(sp)
                    continue
                hidden = sp.get('alpha', 255) == 0
                if groups and (groups[-1][0].get('alpha', 255) == 0) == hidden:
                    groups[-1].append(sp)
                else:
                    groups.append([sp])
            entries.extend((g, direction, angle) for g in groups)
    # a second column of numbered items on the same rows ("1 ... at 7 o'clock.   7 ... at 5")
    starts = _column_starts([(g, dr, an) for g, dr, an in entries])
    split_entries: List[Tuple[List[dict], str, int, bool, bool]] = []
    for ei, (g, dr, an) in enumerate(entries):
        cuts = sorted(k for e, k in starts if e == ei)
        bank = _word_bank_cuts([(s['bbox'][0], s['bbox'][2], s.get('text', ''), s.get('size', 10)) for s in g]) \
            if dr == 'h' and not an and not cuts else []
        cuts = cuts or bank
        prev = 0
        for k in cuts + [len(g)]:
            if k > prev:
                split_entries.append((g[prev:k], dr, an, prev in cuts and not bank, bool(bank)))
            prev = k
    for spans, direction, angle, col_start, cell in split_entries:
        bullet = False
        if direction == 'h' and not angle and spans[0].get('alpha', 255) == 0:
            # a drawn round bullet the OCR layer read as "C" / "0" in front of the
            # text of the same line: drop it (it stays in the image), mark the row
            lead = [i for i, s in enumerate(spans) if s.get('text', '').strip()]
            if len(lead) >= 2:
                a, b = spans[lead[0]], spans[lead[1]]
                t = a['text'].strip()
                nt = b['text'].strip()[:1]
                round_ = len(t) == 1 and (t in BULLET_GLYPHS or t in OCR_BULLET_GLYPHS or t == '~') \
                    and b['bbox'][0] - a['bbox'][2] >= 0.4 * b['size']
                if (round_ or _ocr_box_bullet(t, a, b)) and (nt.isalpha() or nt in '\'"‘“('):
                    bullet_cols.append((float(a['bbox'][0]), float(b['bbox'][0])))
                    spans = spans[lead[1]:]
                    bullet = True
            spans = _drop_lead_noise(spans)
        text = normalize_text(''.join(s['text'] for s in spans)).strip()
        if not text:
            continue
        main = max(spans, key=lambda s: len(s['text'].strip()))
        x0 = min(s['bbox'][0] for s in spans); y0 = min(s['bbox'][1] for s in spans)
        x1 = max(s['bbox'][2] for s in spans); y1 = max(s['bbox'][3] for s in spans)
        bold, italic, size = _style([(s['text'], bool(int(s.get('flags', 0)) & 16),
                                      bool(int(s.get('flags', 0)) & 2), s['size']) for s in spans])
        cb = [x0, y0, x1, y1]
        ox, oy = main['origin']
        if direction == 'v':
            base = float(ox)
        else:
            base = float(point_to_frame(ox, oy, W, H, angle)[1])
        out.append(RawLine(
            bbox=to_frame(cb, W, H, angle),
            baseline=base,
            text=text,
            size=size,
            color=_int2rgb(int(main.get('color', 0))),
            font=str(main.get('font', '')),
            bold=bold, italic=italic,
            hidden=main.get('alpha', 255) == 0,
            direction=direction, angle=angle, cbbox=cb, page_wh=(W, H), bullet=bullet,
            col_start=col_start, cell=cell,
        ))
    # bullet columns also from lone bullet lines ("0" with the row's text in another line)
    for rl in out:
        t = rl.text.strip()
        if rl.hidden and rl.direction == 'h' and not rl.angle and len(t) == 1 \
                and (t in BULLET_GLYPHS or t in OCR_BULLET_GLYPHS):
            nxt = [o for o in out if o is not rl and o.bbox[0] > rl.bbox[2]
                   and min(o.bbox[3], rl.bbox[3]) - max(o.bbox[1], rl.bbox[1]) > 0.3 * (o.bbox[3] - o.bbox[1])]
            if nxt:
                o = min(nxt, key=lambda o: o.bbox[0])
                if o.bbox[0] - rl.bbox[2] >= 0.4 * o.size:
                    bullet_cols.append((rl.bbox[0], o.bbox[0]))
    _strip_inline_bullets(out, bullet_cols)
    out = _drop_mark_fragments(out)
    out = _join_split_rows(out)
    for rl in out:
        best, best_a = None, 0.0
        for i, im in enumerate(images):
            a = intersection_area(rl.cbbox, im.bbox)
            if a > best_a:
                best, best_a = i, a
        rl.image_idx = best
    return out


def _compatible(a: RawLine, b: RawLine) -> bool:
    if a.direction != b.direction or a.hidden != b.hidden or a.angle != b.angle:
        return False
    s = max(a.size, b.size)
    if abs(a.size - b.size) > 0.15 * s:
        return False
    if a.direction == 'h':
        gap = b.baseline - a.baseline
        if gap <= 0.3 * s or gap > 1.8 * s:
            return False
        ov = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
        return ov >= 0.3 * min(a.bbox[2] - a.bbox[0], b.bbox[2] - b.bbox[0])
    gap = abs(b.baseline - a.baseline)
    if gap <= 0.3 * s or gap > 1.8 * s:
        return False
    ov = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
    return ov >= 0.3 * min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])


def group_lines(lines: List[RawLine]) -> List[List[RawLine]]:
    """Heuristic paragraph grouping used when no layout (MinerU) is available."""
    pools = []
    for ang in sorted({l.angle for l in lines if l.direction == 'h'}):
        pools.append(sorted([l for l in lines if l.direction == 'h' and l.angle == ang],
                            key=lambda l: (l.baseline, l.bbox[0])))
    pools.append(sorted([l for l in lines if l.direction == 'v'], key=lambda l: (-l.bbox[0], l.bbox[1])))
    groups: List[List[RawLine]] = []
    for pool in pools:
        open_groups: List[List[RawLine]] = []
        for ln in pool:
            target = None
            for g in open_groups:
                if _compatible(g[-1], ln):
                    target = g
                    break
            if target is None:
                target = []
                open_groups.append(target)
                groups.append(target)
            target.append(ln)
    return groups


BULLET_GLYPHS = set('○●•◦□■▪▫◯‣⁃–')
OCR_BULLET_GLYPHS = set('0oOCcQ')  # how OCR layers read a drawn round bullet


def _is_badge_noise(first: RawLine, nxt: RawLine) -> bool:
    """A scan's OCR layer reads a drawn badge left of a heading ("93.2" in a dark oval) as a
    piece of its own on the heading's row: punctuation ("-", "~-.,") set well apart, or one
    letter much taller than the text ("G"). Joined into the heading, its box would erase the
    badge and the translation would run over it.

    >>> mk = lambda x0, y0, x1, y1, t: RawLine([x0, y0, x1, y1], y1 - 4, t, 13.5, [0, 0, 0], 'f', False, False, True, 'h')
    >>> _is_badge_noise(mk(55, 65, 62, 84, '-'), mk(107, 65, 600, 84, 'In some of these'))
    True
    >>> _is_badge_noise(mk(55, 248, 70, 297, 'G'), mk(106, 270, 600, 289, 'What do you say'))
    True
    >>> _is_badge_noise(mk(106, 88, 113, 107, '1'), mk(124, 88, 300, 107, 'The woman'))
    False
    >>> _is_badge_noise(mk(60, 88, 70, 107, 'A'), mk(124, 88, 300, 107, 'Infinitive'))
    False

    The check box in front of an example, read as a letter a square looks like or as a mark
    ("U I don't want...", "L Amy is...", '" He's late'); a dotted blank is text:

    >>> _is_badge_noise(mk(136, 876, 150, 894, 'U'), mk(164, 876, 400, 894, "I don't want"))
    True
    >>> _is_badge_noise(mk(137, 467, 145, 485, '"'), mk(164, 467, 400, 485, "He's late again."))
    True
    >>> _is_badge_noise(mk(130, 467, 160, 485, '....'), mk(172, 467, 400, 485, "£100."))
    False
    """
    t = first.text.strip()
    if not first.hidden or not t or len(t) > 5 or any(c.isdigit() for c in t):
        return False
    gap = nxt.bbox[0] - first.bbox[2]
    h, nh = first.bbox[3] - first.bbox[1], nxt.bbox[3] - nxt.bbox[1]
    nx = nxt.text.lstrip()[:1]
    starts = nx.isupper() or nx in '\'"‘“'
    if not any(c.isalnum() for c in t):
        if re.fullmatch(r'[.…_]{3,}', t):
            return False
        return gap >= 2 * nxt.size or (starts and gap >= 0.8 * nxt.size and len(t) <= 5)
    if t in _BOX_READS and starts and 0.4 * nxt.size <= gap <= 2 * nxt.size:
        return True
    return len(t) == 1 and t.isupper() and h >= 1.8 * nh and gap >= nxt.size


# what OCR makes of an empty check box
_BOX_READS = {'U', 'L', 'C', 'D', 'O', 'Q', 'J', 'CJ', 'LJ', 'C\'', 'U\'', 'D\'', 'O\''}


def _is_bullet(first: RawLine, nxt: RawLine) -> bool:
    t = first.text.strip()
    if len(t) != 1:
        return False
    if t in BULLET_GLYPHS:
        return True
    # a letter look-alike only in an OCR layer, and only set apart from the text after it
    return first.hidden and t in OCR_BULLET_GLYPHS and nxt.bbox[0] - first.bbox[2] >= 0.4 * nxt.size


_NUM_ITEM = None


def mark_numbered(rows: List[RawLine]) -> List[RawLine]:
    """Rows that start a numbered list ("1 It was warm...", "2 The film...") are flagged
    ``bullet`` so ``split_at_bullets`` gives one block per item. Only rows whose numbers run
    1-by-1 (at least two of them) count: "35 years old" wrapped to a line start does not.

    >>> mk = lambda y, t: RawLine([0, y, 200, y + 10], y + 8, t, 10, [0, 0, 0], 'f', False, False, True, 'h')
    >>> rows = mark_numbered([mk(0, '1 It was warm, so I took off'), mk(12, 'my coat. (take)'), mk(24, '2 The film was'),
    ...                       mk(36, '3 I knew Sarah'), mk(48, '35 years old.')])
    >>> [[l.text for l in g] for g in split_at_bullets(rows)]
    [['1 It was warm, so I took off', 'my coat. (take)'], ['2 The film was'], ['3 I knew Sarah', '35 years old.']]
    """
    import re
    global _NUM_ITEM
    if _NUM_ITEM is None:
        _NUM_ITEM = re.compile(r'^\(?(\d{1,2})[.)]?\s+\S')
    nums = []
    for i, r in enumerate(rows):
        m = _NUM_ITEM.match(r.text.strip())
        if m:
            nums.append((i, int(m.group(1))))
    run = []
    for i, n in nums:
        if run and n == run[-1][1] + 1:
            run.append((i, n))
        elif not run or len(run) < 2:
            run = [(i, n)]
    if len(run) >= 2:
        for i, _ in run:
            rows[i].bullet = True
    return rows


_SENT_END = re.compile(r'[.?!]["\'’”)]?$')


def split_sentences(lines: List[RawLine]) -> List[List[RawLine]]:
    """A cell that lists one sentence per line (a speech bubble of exercise questions: "What's
    Mark's sister like?" / "Is everything going well?" / ...) -> one group per sentence, so each
    is translated and placed on its own line (translated as one cell, Google joins two of them
    and every later answer slips a line). A line continues the one above unless that one ends
    a sentence and this one starts a new one (capital or digit). Cells with fewer than three
    sentences stay whole.

    >>> mk = lambda y, t: RawLine([0, y, 200, y + 14], y + 11, t, 13, [0, 0, 0], 'f', False, False, True, 'h')
    >>> ls = [mk(0, 'Are you hungry?'), mk(20, 'Can you play chess?'), mk(40, 'I hear your car broke down'),
    ...       mk(60, 'again yesterday.'), mk(80, 'Do you like caviar?')]
    >>> [[l.text for l in g] for g in split_sentences(ls)]
    [['Are you hungry?'], ['Can you play chess?'], ['I hear your car broke down', 'again yesterday.'], ['Do you like caviar?']]
    >>> len(split_sentences([mk(0, 'It is big.'), mk(20, 'It is red.')]))
    1
    """
    if len(lines) < 3 or lines[0].direction != 'h':
        return [lines]
    groups: List[List[RawLine]] = [[lines[0]]]
    for ln in lines[1:]:
        prev = groups[-1][-1].text.rstrip()
        t = ln.text.lstrip()
        if _SENT_END.search(prev) and (t[:1].isupper() or t[:1].isdigit()):
            groups.append([ln])
        else:
            groups[-1].append(ln)
    return groups if len(groups) >= 3 else [lines]


def split_at_bullets(lines: List[RawLine]) -> List[List[RawLine]]:
    """A layout paragraph that swallowed a bulleted list -> one group per item."""
    out: List[List[RawLine]] = []
    for ln in lines:
        if not out or getattr(ln, 'bullet', False) or out[-1][-1].cell:
            out.append([])
        out[-1].append(ln)
    return out


def merge_rows(lines: List[RawLine], cell_gap: float = 0.0) -> List[RawLine]:
    """Join lines of one group that sit on the same row (OCR layers split a row at a bullet,
    a bold word or a wide gap). A lone bullet glyph at the start of a row with other text
    (a round bullet OCR'd as "0") is dropped - the drawn bullet stays in the image - and the
    row is flagged ``bullet`` (see ``split_at_bullets``). With ``cell_gap`` (tables), pieces
    farther apart than that many font sizes stay apart.
    Returns lines sorted top-to-bottom, each row one RawLine.

    >>> mk = lambda x0, y0, x1, t, s=13: RawLine([x0, y0, x1, y0 + 14], y0 + 11, t, s, [0, 0, 0], 'f', False, False, True, 'h')
    >>> rows = merge_rows([mk(136, 323, 150, '0', 18), mk(163, 327, 316, 'I work in'), mk(317, 327, 400, 'a store.'),
    ...                    mk(136, 342, 150, '0', 18), mk(163, 346, 300, 'We invited them')])
    >>> [r.text for r in rows], measure_block(rows)['line_spacing']
    (['I work in a store.', 'We invited them'], 1.462)
    >>> [[l.text for l in g] for g in split_at_bullets(rows + [mk(163, 365, 250, 'to the party.')])]
    [['I work in a store.'], ['We invited them', 'to the party.']]
    >>> [r.text for r in merge_rows([mk(62, 726, 123, 'Sarcoidosis', 12), mk(289, 726, 351, 'Lymphoma', 12)], 2.0)]
    ['Sarcoidosis', 'Lymphoma']
    >>> [r.text for r in merge_rows([mk(378, 353, 480, 'Yes, but ....... .. ..'), mk(659, 353, 713, 'for ages.')], 2.0)]
    ['Yes, but ....... .. .. for ages.']
    """
    if len(lines) < 2 or lines[0].direction != 'h':
        return lines
    rows: List[List[RawLine]] = []
    for ln in sorted(lines, key=lambda l: ((l.bbox[1] + l.bbox[3]) / 2, l.bbox[0])):  # frame space
        h = ln.bbox[3] - ln.bbox[1]
        for row in rows:
            r0, r1 = min(l.bbox[1] for l in row), max(l.bbox[3] for l in row)
            rh = r1 - r0
            if min(r1, ln.bbox[3]) - max(r0, ln.bbox[1]) > 0.5 * min(h, rh):
                row.append(ln)
                break
        else:
            rows.append([ln])
    for row in rows:
        row.sort(key=lambda l: l.bbox[0])
    split_rows = set()   # ids of rows cut into cells: each comes out as a cell of its own
    if cell_gap:   # table cells side by side ("Sarcoidosis      Lymphoma"): not one row
        cut = []
        for row in rows:
            segs, seg = [], [row[0]]
            for l in row[1:]:
                prev_t, t = seg[-1].text.rstrip(), l.text.lstrip()
                # an answer line "Yes, but ...... ___ for ages.": the gap is the blank, and the
                # piece after it goes on the sentence (lower case) - one row, not two cells
                goes_on = prev_t.endswith(('..', '…', '_')) or (t[:1].islower() and prev_t[-1:] not in '.?!:')
                if not goes_on and l.bbox[0] - seg[-1].bbox[2] >= cell_gap * max(l.size, seg[-1].size):
                    segs.append(seg)
                    seg = []
                seg.append(l)
            segs.append(seg)
            if len(segs) > 1:
                split_rows.update(id(s) for s in segs)
            cut.extend(segs)
        rows = cut
    out: List[RawLine] = []
    for row in rows:
        if id(row) in split_rows:
            n_out = len(out)
            out.extend(merge_rows(row))   # pieces of the cell (one row): joined as usual
            for l in out[n_out:]:
                l.cell = l.bullet = True
            continue
        if len(row) >= 3 and len(_word_bank_cuts([(l.bbox[0], l.bbox[2], l.text, l.size) for l in row])) == len(row) - 1:
            for l in row:
                l.cell = True
        if any(l.cell for l in row):   # a word bank: every word its own block, in place
            for l in row:
                l.bullet = True
                out.append(l)
            continue
        while len(row) > 1 and _is_badge_noise(row[0], row[1]):
            row[0].used = True   # left out of every block: the badge's pixels stay as drawn
            row = row[1:]
        bullet = len(row) > 1 and _is_bullet(row[0], row[1])
        if bullet:
            row[0].used = True
            row = row[1:]
        bullet = bullet or row[0].bullet   # or dropped already at extraction
        if len(row) == 1:
            row[0].bullet = bullet
            out.append(row[0])
            continue
        main = max(row, key=lambda l: len(l.text))
        for l in row:
            l.used = True
        bold, italic, size = _style([(l.text, l.bold, l.italic, l.size) for l in row])
        out.append(RawLine(bullet=bullet,
            bbox=[min(l.bbox[0] for l in row), min(l.bbox[1] for l in row),
                  max(l.bbox[2] for l in row), max(l.bbox[3] for l in row)],
            baseline=main.baseline, text=' '.join(l.text for l in row),
            size=size, color=main.color, font=main.font,
            bold=bold, italic=italic, hidden=main.hidden, direction=main.direction,
            angle=main.angle,
            cbbox=[min(l.cbbox[0] for l in row), min(l.cbbox[1] for l in row),
                   max(l.cbbox[2] for l in row), max(l.cbbox[3] for l in row)],
            page_wh=main.page_wh, image_idx=main.image_idx))
    out.sort(key=lambda l: (l.baseline, l.bbox[0]))
    return out


def measure_block(lines: List[RawLine], default_line_spacing: float = 1.15) -> dict:
    """Font size, color, line spacing (baseline pitch / size) and alignment for a group.
    The size is the one most letters have (a line of only a dotted blank does not count)."""
    size = _style([(l.text, False, False, l.size) for l in lines])[2]
    direction = lines[0].direction
    res = {'font_size': size, 'direction': direction, 'line_spacing': default_line_spacing,
           'letter_spacing': 0.0, 'align': 'left'}
    if len(lines) >= 2:
        bases = [l.baseline for l in lines]
        diffs = [abs(b - a) for a, b in zip(bases, bases[1:])]
        ls = round(median(diffs) / size, 3) if size > 0 else default_line_spacing
        # below ~0.8 the "lines" overlap: not a real line pitch (same-row pieces, overprint)
        res['line_spacing'] = ls if ls >= 0.8 else default_line_spacing
    tol = 0.5 * size
    if direction == 'h' and len(lines) >= 2:
        x0s = [l.bbox[0] for l in lines]; x1s = [l.bbox[2] for l in lines]
        cxs = [l.cx for l in lines]
        body = lines[:-1]
        left = max(x0s) - min(x0s) <= tol
        right = max(x1s) - min(x1s) <= tol
        center = max(cxs) - min(cxs) <= tol
        body_right = len(body) >= 2 and max(l.bbox[2] for l in body) - min(l.bbox[2] for l in body) <= tol
        # a numbered item whose next lines are indented past the number ("6 Your friend ... /
        #     Have you finished the work ...") is a hanging indent, however centred it looks
        hanging = bool(re.match(r'\s*\(?\d{1,3}[.)]?\s', lines[0].text)) and \
            all(x >= x0s[0] - tol for x in x0s[1:])
        if left and body_right and not right:
            res['align'] = 'justify'
        elif left and right and len(lines) >= 3:
            res['align'] = 'justify'
        elif left:
            res['align'] = 'left'
        elif right and not hanging:
            res['align'] = 'right'
        elif center and not hanging:
            res['align'] = 'center'
    return res


def lines_to_block(lines: List[RawLine], images: Sequence[ImageInfo], page_idx: int, det_model: str,
                   default_line_spacing: float = 1.15) -> PdfTextBlock:
    m = measure_block(lines, default_line_spacing)
    x0 = min(l.bbox[0] for l in lines); y0 = min(l.bbox[1] for l in lines)
    x1 = max(l.bbox[2] for l in lines); y1 = max(l.bbox[3] for l in lines)
    hidden = lines[0].hidden
    img_ref = None
    idxs = [l.image_idx for l in lines if l.image_idx is not None]
    if idxs:
        im = images[max(set(idxs), key=idxs.count)]
        img_ref = {'page': page_idx, 'xref': im.xref, 'occurrence': im.occurrence}
    main = max(lines, key=lambda l: len(l.text))
    bold, italic, _ = _style([(l.text, l.bold, l.italic, l.size) for l in lines])
    for l in lines:
        l.used = True
    # geometry was measured in the text's frame; store it in page space
    angle = lines[0].angle if len({l.angle for l in lines}) == 1 else 0
    W, H = lines[0].page_wh
    back = (lambda r: from_frame(r, W, H, angle)) if angle else (lambda r: list(r))
    return PdfTextBlock(
        xyxy=back([x0, y0, x1, y1]) if angle else [min(l.cbbox[0] for l in lines), min(l.cbbox[1] for l in lines),
                                                    max(l.cbbox[2] for l in lines), max(l.cbbox[3] for l in lines)],
        source='pdf_hidden' if hidden else 'pdf_text',
        det_model=det_model,
        lines=[LineInfo(bbox=list(l.cbbox), baseline=l.baseline, text=l.text) for l in lines],
        text=[l.text for l in lines],
        direction=m['direction'], angle=angle, align=m['align'], font_size=m['font_size'],
        line_spacing=m['line_spacing'], letter_spacing=m['letter_spacing'],
        color=list(main.color), bold=bold, italic=italic,
        image_ref=img_ref if hidden else None,
    )


def split_labels(group: List[RawLine], min_words: int = 1) -> List[List[RawLine]]:
    """Figure labels / table cells: every line is its own item unless it continues the line
    above: the line above ends with '-' or ',', or this one starts in lower case and the one
    above has at least ``min_words`` words (tables: 3, so a column of one-word cells
    "enjoyed / saw / went" stays apart while a wrapped sentence is kept whole).

    >>> mk = lambda y, t: RawLine([0, y, 60, y + 10], y + 8, t, 10, [0, 0, 0], 'f', False, False, True, 'h')
    >>> [[l.text for l in g] for g in split_labels([mk(0, 'ĐẠI CHI TRÊN'), mk(12, 'Xương đòn'), mk(24, 'Xương'),
    ...                                             mk(36, 'cánh tay'), mk(48, 'Upper-'), mk(60, 'Limb')])]
    [['ĐẠI CHI TRÊN'], ['Xương đòn'], ['Xương', 'cánh tay'], ['Upper-', 'Limb']]
    >>> [[l.text for l in g] for g in split_labels([mk(0, 'enjoyed'), mk(12, 'saw'), mk(24, 'It is said that she runs'),
    ...                                             mk(36, 'ten miles a day.')], min_words=3)]
    [['enjoyed'], ['saw'], ['It is said that she runs', 'ten miles a day.']]

    When the gaps between lines come in two sizes (lines of a label tight, labels apart),
    the gap decides: a scan's OCR starts a line of a label with a capital ("Medial circorn" /
    "Ilex femoral" / "artery").

    >>> mk2 = lambda y, t: RawLine([0, y, 40, y + 5], y + 4, t, 5, [0, 0, 0], 'f', False, False, True, 'h')
    >>> [[l.text for l in g] for g in split_labels([mk2(266, 'Lateral Circumflex'), mk2(273, 'femoral artery'),
    ...     mk2(284, 'Femoral artery'), mk2(295, 'Medial circorn'), mk2(301, 'Ilex femoral'), mk2(308, 'artery')])]
    [['Lateral Circumflex', 'femoral artery'], ['Femoral artery'], ['Medial circorn', 'Ilex femoral', 'artery']]
    """
    gaps = [b.bbox[1] - a.bbox[3] for a, b in zip(group, group[1:])]
    thr = None
    if len(gaps) >= 2:
        lo, hi = min(gaps), max(gaps)
        h = sorted(l.bbox[3] - l.bbox[1] for l in group)[len(group) // 2]
        if lo >= -0.2 * h and hi - lo >= 0.6 * h and hi >= 2 * max(lo, 0.1 * h):
            thr = (lo + hi) / 2
    out: List[List[RawLine]] = []
    for ln in group:
        t = ln.text.strip()
        prev = out[-1][-1].text.rstrip() if out else ''
        if out and thr is not None and prev[-1:] not in ('-', ','):
            if ln.bbox[1] - out[-1][-1].bbox[3] < thr:
                out[-1].append(ln)
            else:
                out.append([ln])
            continue
        if out and (prev[-1:] in ('-', ',') or (t[:1].islower() and len(prev.split()) >= min_words)):
            out[-1].append(ln)
        else:
            out.append([ln])
    return out


TABLE_DPI = 150


def _rule_mask(ink, dpi: int, horizontal: bool):
    """Long thin runs of ink: table rules. Runs of >= ~9 pt are kept, scan breaks of a few px
    bridged, then only components >= ~22 pt long and at most ~2 pt thick survive (a word
    whose letters touch is long too, but as thick as the x-height).

    >>> import numpy as np
    >>> ink = np.zeros((60, 200), np.uint8); ink[10, 5:195] = 1; ink[10, 100:103] = 0   # broken rule
    >>> ink[30:42, 20:120] = 1                                                          # a "word"
    >>> m = _rule_mask(ink, 150, True); bool(m[10, 101]), bool(m[35, 50])
    (True, False)
    """
    import cv2
    import numpy as np
    L, L1, thick = int(0.3 * dpi), max(5, int(0.12 * dpi)), max(3, int(round(0.03 * dpi)))
    k = lambda n: cv2.getStructuringElement(cv2.MORPH_RECT, (n, 1) if horizontal else (1, n))  # noqa: E731
    m = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_OPEN, k(L1)), cv2.MORPH_CLOSE, k(7))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    length = st[:, cv2.CC_STAT_WIDTH] if horizontal else st[:, cv2.CC_STAT_HEIGHT]
    across = st[:, cv2.CC_STAT_HEIGHT] if horizontal else st[:, cv2.CC_STAT_WIDTH]
    # a skewed scan rule drifts a few px across its length: compare its mean thickness
    area = st[:, cv2.CC_STAT_AREA]
    good = (length >= L) & ((area / np.maximum(length, 1) <= thick) | (across <= thick))
    good[0] = False
    return good[lab]


def table_rules(page: fitz.Page, region, dpi: int = TABLE_DPI):
    """Ruling lines of a table region as two boolean masks (horizontal, vertical) in a
    raster of ``region`` at ``dpi``; None when the table is not ruled both ways (or the page
    is rotated: line boxes and the raster would not share axes)."""
    import cv2
    import numpy as np
    if int(page.rotation or 0) % 360:
        return None
    pix = page.get_pixmap(clip=fitz.Rect(region), dpi=dpi, colorspace=fitz.csGRAY)
    if pix.width < 20 or pix.height < 20:
        return None
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ink = (gray < 200).astype(np.uint8)  # scanned rules are thin and grey
    hm, vm = _rule_mask(ink, dpi, True), _rule_mask(ink, dpi, False)
    if not hm.any() or not vm.any():
        return None
    return hm, vm


def cell_groups(lines: List[RawLine], rules, region, dpi: int = TABLE_DPI) -> List[List[RawLine]]:
    """Lines of a ruled table grouped by cell: two lines are in one cell when they stack
    (or sit on one row) with no ruling line between them.

    >>> import numpy as np
    >>> hm = np.zeros((100, 200), bool); vm = np.zeros((100, 200), bool)
    >>> hm[50, :] = True; vm[:, 100] = True      # 2x2 grid at 72 dpi (1 px = 1 pt)
    >>> mk = lambda x0, y0, t: RawLine([x0, y0, x0 + 40, y0 + 10], y0 + 8, t, 10, [0, 0, 0], 'f', False, False, True, 'h')
    >>> ls = [mk(5, 5, 'Nhân lưng'), mk(5, 17, '(lateral'), mk(50, 17, 'dorsal)'), mk(5, 60, 'Gò'), mk(110, 5, 'Hồi')]
    >>> sorted(sorted(l.text for l in g) for g in cell_groups(ls, (hm, vm), [0, 0, 200, 100], 72))
    [['(lateral', 'Nhân lưng', 'dorsal)'], ['Gò'], ['Hồi']]
    """
    hm, vm = rules
    H, W = hm.shape
    k = dpi / 72.0

    def px(x, y):
        return int(round((x - region[0]) * k)), int(round((y - region[1]) * k))

    def h_sep(a, b):  # a above b
        x0, x1 = max(a.cbbox[0], b.cbbox[0]), min(a.cbbox[2], b.cbbox[2])
        (px0, py0), (px1, py1) = px(x0, a.cy), px(x1, b.cy)
        sub = hm[max(0, py0):min(H, py1 + 1), max(0, px0):min(W, px1)]
        return sub.size == 0 or (sub.mean(axis=1) >= 0.5).any()

    def v_sep(a, b):  # a left of b
        y0, y1 = max(a.cbbox[1], b.cbbox[1]), min(a.cbbox[3], b.cbbox[3])
        (px0, py0), (px1, py1) = px(a.cx, y0), px(b.cx, y1)
        sub = vm[max(0, py0):min(H, py1), max(0, px0):min(W, px1 + 1)]
        return sub.size == 0 or (sub.mean(axis=0) >= 0.5).any()

    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(lines):
        for j, b in enumerate(lines):
            if j <= i:
                continue
            xo = min(a.cbbox[2], b.cbbox[2]) - max(a.cbbox[0], b.cbbox[0])
            yo = min(a.cbbox[3], b.cbbox[3]) - max(a.cbbox[1], b.cbbox[1])
            hmin = min(a.cbbox[3] - a.cbbox[1], b.cbbox[3] - b.cbbox[1])
            if yo > 0.5 * hmin:
                up, lo = (a, b) if a.cx <= b.cx else (b, a)
                joined = not v_sep(up, lo)
            elif xo > 0:
                up, lo = (a, b) if a.cy <= b.cy else (b, a)
                joined = not h_sep(up, lo)
            else:
                joined = False
            if joined:
                parent[find(i)] = find(j)
    groups = {}
    for i, l in enumerate(lines):
        groups.setdefault(find(i), []).append(l)
    return list(groups.values())


def split_at_rules(lines: List[RawLine], rules, region, words, dpi: int = TABLE_DPI) -> List[RawLine]:
    """Lines of a ruled table cut where a vertical rule crosses them: a scan's OCR layer reads
    a row across two cells as one line ("was I/he/she/it?" for "was" | "I/he/she/it?"),
    and one block for both cells put the translation of both into one. ``words`` are the
    page's words ``(x0, y0, x1, y1, text, ...)``.

    >>> import numpy as np
    >>> hm = np.zeros((40, 200), bool); vm = np.zeros((40, 200), bool); vm[:, 60] = True
    >>> l = RawLine([20, 10, 150, 22], 20, 'was I/he/she/it?', 12, [0, 0, 0], 'f', False, False, True, 'h')
    >>> ws = [(22, 10, 45, 22, 'was'), (80, 10, 150, 22, 'I/he/she/it?')]
    >>> [(x.text, x.bbox) for x in split_at_rules([l], (hm, vm), [0, 0, 200, 40], ws, 72)]
    [('was', [22, 10, 45, 22]), ('I/he/she/it?', [80, 10, 150, 22])]
    """
    import numpy as np
    from dataclasses import replace
    hm, vm = rules
    k = dpi / 72.0
    out: List[RawLine] = []
    for l in lines:
        x0, y0, x1, y1 = l.cbbox or l.bbox
        h = y1 - y0
        py0, py1 = int((y0 + 0.2 * h - region[1]) * k), int(np.ceil((y1 - 0.2 * h - region[1]) * k))
        px0, px1 = int((x0 - region[0]) * k), int(np.ceil((x1 - region[0]) * k))
        sub = vm[max(0, py0):max(0, py1), max(0, px0):max(0, px1)]
        cols = np.nonzero(sub.mean(axis=0) >= 0.6)[0] if sub.size else []
        if l.angle or l.direction != 'h' or not len(cols):
            out.append(l)
            continue
        cuts = [region[0] + (max(0, px0) + c) / k for c in cols]
        mine = sorted((w for w in words if x0 - 1 <= (w[0] + w[2]) / 2 <= x1 + 1
                       and y0 - 1 <= (w[1] + w[3]) / 2 <= y1 + 1 and str(w[4]).strip()), key=lambda w: w[0])
        parts: List[list] = [[]]
        for w in mine:
            if parts[-1] and any(parts[-1][-1][2] <= c <= w[0] + 0.5 for c in cuts):
                parts.append([])
            parts[-1].append(w)
        parts = [p for p in parts if p]
        if len(parts) < 2:
            out.append(l)
            continue
        for p in parts:
            bb = [min(w[0] for w in p), y0, max(w[2] for w in p), y1]
            out.append(replace(l, bbox=list(bb), cbbox=list(bb), text=' '.join(str(w[4]) for w in p)))
    return out


def absorb_orphan_lines(lines: Sequence[RawLine], boxes: List[List[float]]) -> List[List[float]]:
    """Layout boxes grown down over a line no box has that continues the sentence the box ends
    with (MinerU dropped "........ £100." under "... She ...... a dress which"): the line starts
    within half a line of the box's bottom, inside its width, and the box's last line has no
    closing punctuation. Returns new boxes.

    >>> L = lambda t, y, x0=100, x1=500: RawLine([x0, y, x1, y + 12], y + 10, t, 10.0, [0, 0, 0], '', False, False, True, 'h')
    >>> ls = [L('6 Ann ... a dress which', 100), L('......... 100.', 113, 130, 200), L('Next part', 140)]
    >>> absorb_orphan_lines(ls, [[95, 98, 505, 112.5], [95, 138, 505, 153]])
    [[95, 98, 505, 125], [95, 138, 505, 153]]
    >>> ls[0].text = '6 Ann bought a dress.'
    >>> absorb_orphan_lines(ls, [[95, 98, 505, 112.5]])
    [[95, 98, 505, 112.5]]
    """
    boxes = [list(b) for b in boxes]

    def owner(l):
        return next((b for b in boxes if b[0] <= l.cx <= b[2] and b[1] <= l.cy <= b[3]), None)
    for l in sorted(lines, key=lambda l: l.bbox[1]):
        if l.direction != 'h' or l.angle or owner(l) is not None:
            continue
        for b in boxes:
            inside = [m for m in lines if m is not l and m.direction == 'h' and b[0] <= m.cx <= b[2] and b[1] <= m.cy <= b[3]]
            if not inside:
                continue
            low = max(m.bbox[1] for m in inside)
            # the row's last piece (an OCR layer splits a row at its blanks)
            last = max((m for m in inside if m.bbox[1] > low - 0.5 * m.size), key=lambda m: m.bbox[2])
            # closing punctuation; a dotted blank ("... ....") is not
            if (abs(l.bbox[1] - last.bbox[3]) <= 0.5 * l.size and b[0] - 0.5 * l.size <= l.bbox[0]
                    and l.bbox[2] <= b[2] + 0.5 * l.size and l.hidden == last.hidden
                    and not re.search(r'(?<![.\s])[.!?:;)\]"\'”’]\s*$', last.text)):
                b[3] = max(b[3], l.bbox[3])
                break
    return boxes


def harmonize_sizes(blocks: List[PdfTextBlock], tol: float = 0.25) -> None:
    """An OCR layer's sizes are noisy (one item of a list read 13.1 pt, the others 15.1; lines
    of 15.6 among 13.0 on an appendix page): a
    short block (1-2 lines) of a scan within ``tol`` of the page's main body size takes it.
    Headings (larger) and footnotes (smaller by more than ``tol``) keep theirs.

    >>> mk = lambda fs, t, n=1: PdfTextBlock([0, 0, 10, 10], source='pdf_hidden', font_size=fs, text=[t] * n)
    >>> bs = [mk(15.1, 'a' * 200, 5), mk(13.1, '5 at 8.45.'), mk(27.0, 'Exercises'), mk(15.6, 'x y'), mk(11.0, 'note')]
    >>> harmonize_sizes(bs); [b.font_size for b in bs]
    [15.1, 15.1, 27.0, 15.1, 11.0]

    A line read mostly from handwriting ("You ask: .. .. .H.~Y.e HO.(A") gets its size from
    the scribbles: it takes the main size within twice the tolerance.

    >>> bs = [mk(13.5, 'a' * 200, 5), mk(7.7, 'You ask: .. .. .H.~Y.e HO.(A ..~'), mk(7.7, 'tiny note here')]
    >>> harmonize_sizes(bs); [b.font_size for b in bs]
    [13.5, 13.5, 7.7]
    """
    from collections import Counter
    from pdftranslator.utils.ocrfix import garbage_token

    def noisy(b: PdfTextBlock) -> bool:
        toks = ' '.join(b.text).split()
        bad = sum(garbage_token(t) or not any(c.isalnum() for c in t) for t in toks)
        return len(toks) >= 3 and bad >= 0.4 * len(toks)

    weight = Counter()
    for b in blocks:
        if b.source == 'pdf_hidden' and b.font_size > 0:
            weight[round(b.font_size * 2) / 2] += sum(_letters(t) for t in b.text)
    if not weight:
        return
    main = weight.most_common(1)[0][0]
    sizes = [b.font_size for b in blocks if b.source == 'pdf_hidden' and abs(round(b.font_size * 2) / 2 - main) < 0.01]
    main = float(median(sizes)) if sizes else main
    for b in blocks:
        if b.source == 'pdf_hidden' and len(b.text) <= 2 and b.font_size != main and \
                abs(b.font_size - main) <= (2 * tol if noisy(b) else tol) * main:
            b.font_size = main


def blocks_from_text_layer(page: fitz.Page, page_idx: int, images: Sequence[ImageInfo], det_model: str,
                           default_line_spacing: float = 1.15,
                           layout_boxes: Optional[List[List[float]]] = None,
                           figure_regions: Optional[List[List[float]]] = None,
                           table_regions: Optional[List[List[float]]] = None,
                           text_dict: Optional[dict] = None) -> List[PdfTextBlock]:
    """Build blocks; with ``layout_boxes`` (e.g. MinerU paragraphs) lines are assigned to the box
    containing their centre first. Lines in ``figure_regions`` (MinerU figures / tables) are
    labels, not paragraphs (``split_labels``); in ``table_regions`` every line is a cell.
    The rest is grouped heuristically. ``text_dict``: cached text layer (pdf/cache.py)."""
    lines = extract_lines(page, images, text_dict)
    blocks: List[PdfTextBlock] = []
    if layout_boxes:
        layout_boxes = absorb_orphan_lines(lines, layout_boxes)
        for box in layout_boxes:
            members = [l for l in lines if not l.used and box[0] <= l.cx <= box[2] and box[1] <= l.cy <= box[3]]
            # a layout box may mix visible and hidden lines; split them
            for hidden in (False, True):
                part = [l for l in members if l.hidden == hidden]
                if part:
                    mixed = len(set((p.direction, p.angle) for p in part)) > 1
                    for g in group_lines(part) if mixed else [sorted(part, key=lambda l: (l.baseline, l.bbox[0]))]:
                        for item in row_items(g):
                            blocks.append(lines_to_block(item, images, page_idx, det_model, default_line_spacing))

    def _in(l, regions):
        return any(r[0] <= l.cx <= r[2] and r[1] <= l.cy <= r[3] for r in regions or [])

    # ruled tables: one block per cell, whatever its lines say ("Nhân lưng bên" + its
    # English gloss "(lateral dorsal nucleus - LD)" on the next lines is one cell)
    words = None
    for reg in table_regions or []:
        cell_lines = [l for l in lines if not l.used and l.direction == 'h' and not l.angle
                      and reg[0] <= l.cx <= reg[2] and reg[1] <= l.cy <= reg[3]]
        rules = table_rules(page, reg) if cell_lines else None
        if rules is None:
            continue
        if words is None:
            words = page.get_text('words')
        cut = split_at_rules(cell_lines, rules, reg, words)
        if len(cut) != len(cell_lines):
            for l in cell_lines:
                l.used = True
            for l in cut:
                l.used = False
            cell_lines = cut
        cells = cell_groups(cell_lines, rules, reg)
        for g in [[l for l in c if l.hidden == h] for c in cells for h in (False, True)]:
            # a "cell" may be a whole table with only a border: far-apart pieces stay apart
            items = [s for it in split_at_bullets(merge_rows(g, 2.0)) for s in split_sentences(it)] if g else []
            for item in items:
                blk = lines_to_block(item, images, page_idx, det_model, default_line_spacing)
                blk.role = 'table_cell'
                blocks.append(blk)
    if figure_regions or table_regions:
        inside = [l for l in lines if not l.used and (_in(l, figure_regions) or _in(l, table_regions))]
        for g in group_lines(inside):
            for item in split_at_bullets(merge_rows(g, 2.0 if g and _in(g[0], table_regions) else 0.0)):
                if item and item[0].direction == 'h':
                    labels = split_labels(item, 3 if _in(item[0], table_regions) else 1)
                else:
                    labels = [item]
                in_table = bool(item) and _in(item[0], table_regions)
                for lab in labels:
                    blk = lines_to_block(lab, images, page_idx, det_model, default_line_spacing)
                    blk.role = 'table_cell' if in_table else 'figure_label'
                    blocks.append(blk)
    rest = [l for l in lines if not l.used]
    for g in group_lines(rest):
        for item in row_items(g):
            blocks.append(lines_to_block(item, images, page_idx, det_model, default_line_spacing))
    align_cell_columns(blocks)
    harmonize_sizes(blocks)
    return blocks


def align_cell_columns(blocks: List[PdfTextBlock]) -> int:
    """One-line cells say nothing about their alignment; a column of them does: right edges
    in line, left edges ragged (the questions of a speech bubble set flush right) -> right.
    A translation then grows to the left, into its own cell, instead of into the next column.
    Returns the number changed.

    >>> mk = lambda x0, y, x1=349: PdfTextBlock([x0, y, x1, y + 18], font_size=13.5, role='table_cell', text=['q?'],
    ...                                         lines=[LineInfo(bbox=[x0, y, x1, y + 18], baseline=y + 14, text='q?')])
    >>> bs = [mk(189, 283), mk(192, 307), mk(243, 330), mk(221, 353), mk(378, 283, 618)]
    >>> align_cell_columns(bs), [b.align for b in bs]
    (4, ['right', 'right', 'right', 'right', 'left'])

    Left-aligned answers whose right edge two cells of another table further down share:

    >>> bs = [mk(378, 353, 713), mk(378, 569, 714), mk(675, 440, 715), mk(649, 664, 715), mk(649, 739, 710)]
    >>> align_cell_columns(bs)
    0
    """
    # (a cell ending in a fill-in line "........" ends where the line does, not where its text is
    # set: "6 Ten pounds aren't enough. ......" is no right-aligned question)
    cells = [b for b in blocks if b.role == 'table_cell' and b.direction == 'h' and not b.angle
             and len(b.lines) == 1 and b.align == 'left' and not re.search(r'\.{4,}[\s.]*$', ' '.join(b.text))]
    n = 0
    done = set()
    for c in cells:
        if id(c) in done:
            continue
        tol = 0.3 * c.font_size
        same_edge = sorted((d for d in cells if abs(d.x1 - c.x1) <= tol and id(d) not in done), key=lambda d: d.y0)
        # one column is a run of cells close above one another (another table further down
        # may share the right edge by chance)
        runs, run = [], []
        for d in same_edge:
            if run and d.y0 - run[-1].y1 > 3 * c.font_size:
                runs.append(run)
                run = []
            run.append(d)
        runs.append(run)
        for col in runs:
            if len(col) < 3:
                continue
            x0s = sorted(d.x0 for d in col)
            # ragged left: fewer than 60% of the left edges line up with the leftmost one
            if x0s[-1] - x0s[0] < 2 * c.font_size or sum(x - x0s[0] <= c.font_size for x in x0s) >= 0.6 * len(col):
                continue
            for d in col:
                done.add(id(d))
                d.align = 'right'
                n += 1
    return n
