"""Minimum line pitch: the smallest baseline distance before "ỵ" on a line touches "Ổ"
on the next line (spec 2.5 step 3). Brute force: render each glyph in RAM with PyMuPDF and
measure its ink extent; worst case over any horizontal alignment is
``ink_descent("ỵ") + ink_ascent("Ổ")``.
"""
from __future__ import annotations

import functools

import numpy as np
import pymupdf as fitz

from .metrics import FontCache

TOP_GLYPH = 'ỵ'
BOTTOM_GLYPH = 'Ổ'
_RENDER_SIZE = 100.0  # render big once, scale linearly
_SCALE = 4


def _ink_extent(font_path: str, ch: str):
    """Return (ascent, descent) of ``ch`` ink relative to its baseline at ``_RENDER_SIZE`` pt."""
    font = FontCache.get(font_path)
    doc = fitz.open()
    w = font.text_length(ch, fontsize=_RENDER_SIZE) + 2 * _RENDER_SIZE
    page = doc.new_page(width=w, height=4 * _RENDER_SIZE)
    base = 2 * _RENDER_SIZE
    tw = fitz.TextWriter(page.rect)
    tw.append((_RENDER_SIZE, base), ch, font=font, fontsize=_RENDER_SIZE)
    tw.write_text(page)
    pix = page.get_pixmap(matrix=fitz.Matrix(_SCALE, _SCALE), alpha=False, colorspace=fitz.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    rows = np.where((arr < 128).any(axis=1))[0]
    doc.close()
    if rows.size == 0:
        return 0.0, 0.0
    top = rows[0] / _SCALE
    bottom = (rows[-1] + 1) / _SCALE
    return base - top, bottom - base


@functools.lru_cache(maxsize=64)
def _unit_pitch(font_path: str) -> float:
    _, top_descent = _ink_extent(font_path, TOP_GLYPH)
    bottom_ascent, _ = _ink_extent(font_path, BOTTOM_GLYPH)
    return (top_descent + bottom_ascent) / _RENDER_SIZE


def min_pitch(font_path: str, size: float) -> float:
    """Minimum baseline-to-baseline distance in pt for ``size``."""
    return _unit_pitch(font_path) * float(size)


def min_line_spacing(font_path: str) -> float:
    """Same as :func:`min_pitch` expressed as a multiple of the font size."""
    return _unit_pitch(font_path)
