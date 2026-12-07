"""Place a translation inside a box: produces positioned runs used by both the PDF renderer
and the canvas preview, so line breaks are identical everywhere (spec 9.3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from .metrics import TextMeasure


@dataclass
class Run:
    text: str
    x: float        # pen start (left) for horizontal; glyph left for vertical
    y: float        # baseline
    width: float = 0.0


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


def layout_block(text: str, box: Sequence[float], *, align: str, size: float, line_spacing: float,
                 letter_spacing: float, direction: str, font_path: str) -> LayoutResult:
    if direction == 'v':
        return layout_vertical(text, box, size, line_spacing, letter_spacing, font_path)
    return layout_horizontal(text, box, align, size, line_spacing, font_path)
