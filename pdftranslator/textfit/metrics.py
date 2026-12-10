"""Font lookup and text measurement with PyMuPDF (same engine as rendering)."""
from __future__ import annotations

import glob
import os
import os.path as osp
import sys
import threading
from typing import Dict, List, Optional, Tuple

import pymupdf as fitz

from pdftranslator.utils import shared

_WIN_FONTS = osp.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts')

# (regular, bold, italic, bold-italic) candidates, first existing wins
_FAMILY_CANDIDATES = [
    (osp.join(_WIN_FONTS, 'times.ttf'), osp.join(_WIN_FONTS, 'timesbd.ttf'), osp.join(_WIN_FONTS, 'timesi.ttf'), osp.join(_WIN_FONTS, 'timesbi.ttf')),
    ('/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf', '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf',
     '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf', '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf'),
    ('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf',
     '/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf', '/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf'),
    ('/usr/share/fonts/liberation-serif/LiberationSerif-Regular.ttf', '/usr/share/fonts/liberation-serif/LiberationSerif-Bold.ttf',
     '/usr/share/fonts/liberation-serif/LiberationSerif-Italic.ttf', '/usr/share/fonts/liberation-serif/LiberationSerif-BoldItalic.ttf'),
    ('/usr/share/fonts/truetype/croscore/Tinos-Regular.ttf', '/usr/share/fonts/truetype/croscore/Tinos-Bold.ttf',
     '/usr/share/fonts/truetype/croscore/Tinos-Italic.ttf', '/usr/share/fonts/truetype/croscore/Tinos-BoldItalic.ttf'),
]


class FontNotFound(RuntimeError):
    pass


def _style_index(bold: bool, italic: bool) -> int:
    return (1 if bold else 0) + (2 if italic else 0)


def resolve_font_path(font_file: Optional[str] = None, default_font_path: str = '', bold: bool = False,
                      italic: bool = False) -> str:
    """font of the block -> config default -> bundled ``fonts/`` -> Times New Roman -> Liberation/Tinos."""
    for p in (font_file, default_font_path):
        if p and osp.isfile(p):
            return p
    bundled = sorted(glob.glob(osp.join(shared.FONT_DIR, '*.ttf')) + glob.glob(osp.join(shared.FONT_DIR, '*.otf')))
    idx = _style_index(bold, italic)
    for fam in _FAMILY_CANDIDATES:
        if osp.isfile(fam[idx]):
            return fam[idx]
        if osp.isfile(fam[0]) and idx and not bundled:
            return fam[0]
    if bundled:
        return bundled[0]
    raise FontNotFound('No usable font found: set "default_font_path" (e.g. Times New Roman) in the settings.')


_VARIANT_SUFFIX = {
    1: ('bd', 'b', '-bold', 'bold', '_bold', ' bold', '-bd'),
    2: ('i', '-italic', 'italic', '_italic', ' italic', '-oblique', 'oblique', '-it', 'it'),
    3: ('bi', 'z', '-bolditalic', 'bolditalic', '_bolditalic', ' bold italic', '-boldoblique', '-boldit', 'bdit'),
}
_STRIP_SUFFIX = ('-regular', '_regular', ' regular', 'regular', '-roman', '-book', '-normal')
_VARIANT_CACHE: Dict[Tuple[str, int], str] = {}


def variant_font_path(path: str, bold: bool, italic: bool) -> str:
    """The bold / italic / bold-italic file of the family of ``path`` (Times New Roman row of
    the candidates, else a file next to it named like ``<stem>bd``, ``<stem>-Bold``,
    ``<stem>-Italic``...); ``path`` itself when there is none.

    >>> fam = _FAMILY_CANDIDATES[0]
    >>> variant_font_path(fam[0], True, False) == fam[1] or not osp.isfile(fam[1])
    True
    """
    idx = _style_index(bold, italic)
    if not idx or not path:
        return path
    key = (osp.normcase(osp.abspath(path)), idx)
    if key in _VARIANT_CACHE:
        return _VARIANT_CACHE[key]
    found = path
    for fam in _FAMILY_CANDIDATES:
        if any(osp.normcase(osp.abspath(p)) == key[0] for p in fam):
            found = fam[idx] if osp.isfile(fam[idx]) else path
            break
    else:
        d, base = osp.split(path)
        stem, _ = osp.splitext(base)
        low = stem.lower()
        for s in _STRIP_SUFFIX:
            if low.endswith(s):
                low = low[:-len(s)]
                break
        try:
            files = {osp.splitext(f)[0].lower(): f for f in os.listdir(d or '.')
                     if f.lower().endswith(('.ttf', '.otf', '.ttc'))}
        except OSError:
            files = {}
        for suf in _VARIANT_SUFFIX[idx]:
            f = files.get(low + suf)
            if f:
                found = osp.join(d, f)
                break
    _VARIANT_CACHE[key] = found
    return found


class FontCache:
    _lock = threading.Lock()
    _fonts: Dict[str, fitz.Font] = {}

    @classmethod
    def get(cls, path: str) -> fitz.Font:
        with cls._lock:
            f = cls._fonts.get(path)
            if f is None:
                f = fitz.Font(fontfile=path)
                cls._fonts[path] = f
            return f


class TextMeasure:
    """Width / vertical metrics of one font at one size (all in pt)."""

    def __init__(self, font_path: str, size: float):
        self.font_path = font_path
        self.size = float(size)
        self.font = FontCache.get(font_path)
        self.ascender = self.font.ascender * self.size
        self.descender = self.font.descender * self.size  # negative

    def width(self, text: str) -> float:
        return self.font.text_length(text, fontsize=self.size)

    def char_advance(self, ch: str) -> float:
        return self.font.text_length(ch, fontsize=self.size)

    def missing_glyphs(self, text: str) -> List[str]:
        return sorted({ch for ch in text if not ch.isspace() and not self.font.has_glyph(ord(ch))})
