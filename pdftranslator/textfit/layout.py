"""Place a translation inside a box: produces positioned runs used by both the PDF renderer
and the canvas preview, so line breaks are identical everywhere (spec 9.3)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .metrics import TextMeasure


@dataclass
class Run:
    text: str
    x: float        # pen start (left) for horizontal; glyph left for vertical
    y: float        # baseline
    width: float = 0.0
    # inline-styled text (richtext): its own font file / size / style; '' / 0 / None = the
    # layout's font and size, the block's colour
    font_path: str = ''
    size: float = 0.0
    style: object = None


@dataclass
class LayoutResult:
    runs: List[Run] = field(default_factory=list)
    lines: List[str] = field(default_factory=list)
    extent_main: float = 0.0    # longest line (h: width, v: column height)
    extent_stack: float = 0.0   # total stack size (h: height, v: width)
    font_path: str = ''
    size: float = 12.0
    direction: str = 'h'
    broken_word: bool = False   # a word wider than the box was split ("hoặ / c")

    def fits(self, box: Sequence[float], eps: float = 0.01) -> bool:
        w, h = box[2] - box[0], box[3] - box[1]
        if self.direction == 'h':
            return not self.broken_word and self.extent_main <= w + eps and self.extent_stack <= h + eps
        return self.extent_main <= h + eps and self.extent_stack <= w + eps


def wrap_with_ends(text: str, max_len: float, measure) -> List[Tuple[str, bool]]:
    """Like :func:`wrap.wrap_text` but flags the last line of each hard paragraph."""
    from .wrap import wrap_text
    out: List[Tuple[str, bool]] = []
    for para in text.split('\n'):
        lines = wrap_text(para, max_len, measure)
        for i, ln in enumerate(lines):
            out.append((ln, i == len(lines) - 1))
    return out


def layout_horizontal(text: str, box: Sequence[float], align: str, size: float, line_spacing: float,
                      font_path: str) -> LayoutResult:
    m = TextMeasure(font_path, size)
    x0, y0, x1, y1 = box
    width = max(1.0, x1 - x0)
    wrapped = wrap_with_ends(text, width, m.width)
    pitch = line_spacing * size
    res = LayoutResult(font_path=font_path, size=size, direction='h', lines=[w for w, _ in wrapped],
                       broken_word=any(m.width(w) > width for w in text.split()))
    n = len(wrapped)
    res.extent_stack = (m.ascender - m.descender) + (n - 1) * pitch if n else 0.0
    base = y0 + m.ascender
    longest = 0.0
    space_w = m.width(' ')
    for i, (ln, para_end) in enumerate(wrapped):
        y = base + i * pitch
        lw = m.width(ln)
        longest = max(longest, lw)
        if align == 'justify' and not para_end and ' ' in ln.strip():
            words = ln.split()
            words_w = sum(m.width(w) for w in words)
            gap = (width - words_w) / (len(words) - 1)
            if gap < space_w:  # overfull: fall back to normal spacing
                res.runs.append(Run(ln, x0, y, lw))
                continue
            x = x0
            for w in words:
                ww = m.width(w)
                res.runs.append(Run(w, x, y, ww))
                x += ww + gap
            continue
        if align == 'right':
            x = x1 - lw
        elif align == 'center':
            x = x0 + (width - lw) / 2
        else:
            x = x0
        res.runs.append(Run(ln, x, y, lw))
    res.extent_main = longest
    return res


def layout_vertical(text: str, box: Sequence[float], size: float, line_spacing: float, letter_spacing: float,
                    font_path: str) -> LayoutResult:
    """Upright characters stacked top->bottom, columns left->right.
    ``letter_spacing`` is extra space between characters (multiple of size)."""
    m = TextMeasure(font_path, size)
    x0, y0, x1, y1 = box
    col_len = max(1.0, y1 - y0)
    char_pitch = size * (1.0 + letter_spacing)
    per_col = max(1, int((col_len - size) // char_pitch) + 1) if col_len >= size else 1
    cols: List[str] = []
    for para in text.split('\n'):
        chars = [c for c in para if c != '\n']
        if not chars:
            cols.append('')
            continue
        for i in range(0, len(chars), per_col):
            cols.append(''.join(chars[i:i + per_col]))
    col_pitch = line_spacing * size
    res = LayoutResult(font_path=font_path, size=size, direction='v', lines=cols)
    longest = 0
    for ci, col in enumerate(cols):
        cx = x0 + ci * col_pitch
        for k, ch in enumerate(col):
            adv = m.char_advance(ch)
            y = y0 + m.ascender + k * char_pitch
            res.runs.append(Run(ch, cx + (size - adv) / 2, y, adv))
        longest = max(longest, len(col))
    res.extent_main = (size + (longest - 1) * char_pitch) if longest else 0.0
    res.extent_stack = (size + (len(cols) - 1) * col_pitch) if cols else 0.0
    return res


SCRIPT_SCALE = 0.7      # super/subscript size
SUP_RISE = 0.33         # baseline shift (x size)
SUB_DROP = 0.15


def layout_horizontal_rich(spans, box: Sequence[float], align: str, size: float, line_spacing: float,
                           font_for: Callable) -> LayoutResult:
    """:func:`layout_horizontal` for styled spans (utils/richtext.py): same greedy wrap and
    alignment; widths are summed piece by piece, each piece in the font of its style
    (``font_for(style) -> path``), super/subscripts smaller and shifted. With one plain span
    the result equals the plain layout.

    >>> from pdftranslator.utils.richtext import parse_markdown
    >>> from pdftranslator.textfit.metrics import resolve_font_path
    >>> f = resolve_font_path()
    >>> rich = layout_horizontal_rich(parse_markdown('aa bb cc dd ee ff'), [0, 0, 40, 100], 'left', 10, 1.2, lambda s: f)
    >>> plain = layout_horizontal('aa bb cc dd ee ff', [0, 0, 40, 100], 'left', 10, 1.2, f)
    >>> rich.lines == plain.lines, [(r.text, round(r.x, 2), r.y) for r in rich.runs] == [(r.text, round(r.x, 2), r.y) for r in plain.runs]
    (True, True)
    >>> r = layout_horizontal_rich(parse_markdown('the **left** side'), [0, 0, 200, 100], 'left', 10, 1.2, lambda s: f)
    >>> [(x.text, x.style.bold) for x in r.runs]
    [('the ', False), ('left', True), (' side', False)]
    """
    from pdftranslator.utils.richtext import PLAIN
    x0, y0, x1, y1 = box
    width = max(1.0, x1 - x0)
    base_path = font_for(PLAIN)
    base = TextMeasure(base_path, size)
    measures: Dict = {}

    def meas(st):
        m = measures.get(st)
        if m is None:
            m = measures[st] = (font_for(replace(st, script=0)) if st.script else font_for(st),
                                size * (SCRIPT_SCALE if st.script else 1.0))
            m = measures[st] = (m[0], m[1], TextMeasure(m[0], m[1]))
        return m

    def w_of(pieces):
        return sum(meas(st)[2].width(t) for t, st in pieces)

    # paragraphs -> words (lists of (text, style) pieces) and the style of the space after each
    paras: List[List[Tuple[list, object]]] = [[]]
    word: list = []
    pending_space = None
    for sp in spans:
        for ch in sp.text:
            if ch == '\n':
                if word:
                    paras[-1].append((word, None))
                word, pending_space = [], None
                paras.append([])
            elif ch.isspace():
                if word:
                    paras[-1].append((word, sp.style))
                    word = []
            else:
                if word and word[-1][1] == sp.style:
                    word[-1] = (word[-1][0] + ch, sp.style)
                else:
                    word.append((ch, sp.style))
    if word:
        paras[-1].append((word, None))

    def split_long(pieces):
        parts, cur = [], []
        for t, st in pieces:
            for ch in t:
                cand = cur + [(ch, st)]
                if cur and w_of(cand) > width:
                    parts.append(cur)
                    cur = [(ch, st)]
                else:
                    cur = cand
        if cur:
            parts.append(cur)
        return [_merge_pieces(p) for p in parts]

    lines: List[Tuple[list, bool]] = []   # (words with their following space style, paragraph end)
    broken = False
    for para in paras:
        out: List[list] = []
        cur: list = []
        cur_w = 0.0
        for pieces, sp_style in para:
            ww = w_of(pieces)
            broken = broken or ww > width
            sw = meas(cur[-1][1] or PLAIN)[2].width(' ') if cur else 0.0
            if cur_w + sw + ww <= width or not cur and ww <= width:
                cur.append((pieces, sp_style))
                cur_w += sw + ww
                continue
            if cur:
                out.append(cur)
                cur, cur_w = [], 0.0
            if ww > width:
                parts = split_long(pieces)
                out.extend([[(p, None)] for p in parts[:-1]])
                cur, cur_w = [(parts[-1], sp_style)], w_of(parts[-1])
            else:
                cur, cur_w = [(pieces, sp_style)], ww
        out.append(cur)
        for k, ln in enumerate(out):
            lines.append((ln, k == len(out) - 1))

    res = LayoutResult(font_path=base_path, size=size, direction='h', broken_word=broken,
                       lines=[' '.join(''.join(t for t, _ in p) for p, _ in ln) for ln, _ in lines])
    n = len(lines)
    pitch = line_spacing * size
    res.extent_stack = (base.ascender - base.descender) + (n - 1) * pitch if n else 0.0
    baseline0 = y0 + base.ascender
    longest = 0.0

    def emit(pieces, x, y):
        for t, st in _merge_pieces(pieces):
            path, sz, m = meas(st)
            w = m.width(t)
            yy = y - SUP_RISE * size if st.script > 0 else (y + SUB_DROP * size if st.script < 0 else y)
            res.runs.append(Run(t, x, yy, w, font_path=path, size=sz, style=st))
            x += w
        return x

    for i, (ln, para_end) in enumerate(lines):
        y = baseline0 + i * pitch
        flat: list = []
        for k, (pieces, sp_style) in enumerate(ln):
            flat.extend(pieces)
            if k < len(ln) - 1:
                flat.append((' ', sp_style or PLAIN))
        lw = w_of(flat)
        longest = max(longest, lw)
        if align == 'justify' and not para_end and len(ln) > 1:
            words_w = sum(w_of(p) for p, _ in ln)
            gap = (width - words_w) / (len(ln) - 1)
            if gap >= base.width(' '):
                x = x0
                for pieces, _ in ln:
                    x = emit(pieces, x, y) + gap
                continue
        x = x1 - lw if align == 'right' else (x0 + (width - lw) / 2 if align == 'center' else x0)
        emit(flat, x, y)
    res.extent_main = longest
    return res


def _merge_pieces(pieces):
    out = []
    for t, st in pieces:
        if out and out[-1][1] == st:
            out[-1] = (out[-1][0] + t, st)
        elif t:
            out.append((t, st))
    return out


def layout_block(text: str, box: Sequence[float], *, align: str, size: float, line_spacing: float,
                 letter_spacing: float, direction: str, font_path: str, spans=None,
                 font_for: Optional[Callable] = None) -> LayoutResult:
    """``spans`` (richtext, with styles) lays out inline-styled text; ``font_for(style)`` gives
    the font file of a style (default: ``font_path`` for all)."""
    if direction == 'v':
        return layout_vertical(text, box, size, line_spacing, letter_spacing, font_path)
    if spans:
        return layout_horizontal_rich(spans, box, align, size, line_spacing, font_for or (lambda st: font_path))
    return layout_horizontal(text, box, align, size, line_spacing, font_path)
