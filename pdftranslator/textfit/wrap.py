"""Line wrapping: keeps hard ``\\n`` breaks, never breaks inside a word unless the word
alone is wider than the box (then it is split by characters)."""
from __future__ import annotations

from typing import Callable, List

Measure = Callable[[str], float]


def _split_long_word(word: str, max_width: float, measure: Measure) -> List[str]:
    parts, cur = [], ''
    for ch in word:
        if cur and measure(cur + ch) > max_width:
            parts.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        parts.append(cur)
    return parts


def wrap_text(text: str, max_width: float, measure: Measure) -> List[str]:
    """Greedy wrap.

    >>> wrap_text('aa bb cc', 5, len)
    ['aa bb', 'cc']
    >>> wrap_text('a\\nb', 100, len)
    ['a', 'b']
    """
    out: List[str] = []
    for para in text.split('\n'):
        words = para.split()
        if not words:
            out.append('')
            continue
        cur = ''
        for w in words:
            cand = w if not cur else cur + ' ' + w
            if measure(cand) <= max_width or not cur and measure(w) <= max_width:
                cur = cand
                continue
            if cur:
                out.append(cur)
                cur = ''
            if measure(w) > max_width:
                pieces = _split_long_word(w, max_width, measure)
                out.extend(pieces[:-1])
                cur = pieces[-1]
            else:
                cur = w
        out.append(cur)
    return out
