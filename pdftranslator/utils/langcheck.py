"""Cheap check whether a text is already written in the target language.

Used to keep blocks as they are (no redaction, no inpaint, no translation) when a document
is partly in the target language already, e.g. a Vietnamese book whose figures carry
English labels. Only scripts/diacritics that identify a language are used, so the check
says "yes" only when it is sure; anything unsure is translated as usual.

>>> already_in_language('Ống thông tĩnh mạch trung ương đặt qua đường dưới đòn', 'Tiếng Việt')
True
>>> already_in_language('Internal jugular vein', 'Tiếng Việt')
False
>>> already_in_language('Hình 9.5', 'Tiếng Việt')
True
>>> already_in_language('Right atrium (RA)', 'Tiếng Việt'), already_in_language('A', 'Tiếng Việt')
(False, False)
>>> already_in_language('Café au lait spots', 'Tiếng Việt')
False
>>> already_in_language('Catheter trung tâm đặt qua đường ngoại vi (PICC)', 'Tiếng Việt')
True
>>> already_in_language('Catheter Động Mạch Phổi (Catheter Swan-Ganz)', 'Tiếng Việt')
True
>>> already_in_language('Department of Radiology, Việt Đức Hospital', 'Tiếng Việt')
False
>>> already_in_language('The patient was transferred from Hà Nội yesterday', 'Tiếng Việt')
False
>>> already_in_language('3.1.1. Nhân bên lưng (lateral dorsal nucleus LD)', 'Tiếng Việt')
True
>>> already_in_language('Cơ nhẫn phễu sau (posterior cricoarytenoid', 'Tiếng Việt')
True
>>> already_in_language('Lateral nucleus (nhân bên)', 'Tiếng Việt')
False
>>> already_in_language('胸部X線写真', '日本語'), already_in_language('胸部X線', '简体中文')
(True, True)
"""
from __future__ import annotations

import re
import unicodedata

# letters only Vietnamese uses among Latin scripts (đ, ơ, ư, ă and the stacked tone marks)
_VI_ONLY = set('đơưăĐƠƯĂ')
_VI_TONES = {'̀', '́', '̃', '̉', '̣'}  # huyền sắc ngã hỏi nặng
_WORD = re.compile(r'[^\W\d_]+', re.UNICODE)
_VI_WORDS = {'hình', 'bảng', 'và', 'của', 'các', 'là', 'có', 'không', 'được', 'trong', 'với', 'một', 'những',
             'phải', 'trái', 'trên', 'dưới', 'ống', 'phổi', 'tim', 'mạch'}


_EN_FUNCTION = {'the', 'of', 'and', 'in', 'to', 'with', 'for', 'is', 'are', 'was', 'were', 'an', 'on', 'by',
                'from', 'at', 'as', 'or', 'this', 'that', 'be', 'it', 'its', 'not', 'which'}

# an unaccented Vietnamese syllable: onset + vowels + final (also matches some English words,
# so it only counts once a sure Vietnamese word was seen)
_VI_SYLLABLE = re.compile(r'^(ngh|ng|nh|ch|tr|th|kh|ph|gh|gi|qu|[bcdghklmnprstvx])?'
                          r'[aeiouyâêôăơư]{1,3}(ng|nh|ch|[cmnpt])?$')


def _is_vi_word(w: str) -> bool:
    """Sure Vietnamese: đ/ơ/ư/ă, hook or dot below, or a tone stacked on another mark."""
    if any(c in _VI_ONLY for c in w):
        return True
    d = unicodedata.normalize('NFD', w.lower())
    marks = [c for c in d if unicodedata.combining(c)]
    if any(m in ('̉', '̣') for m in marks):
        return True
    if len(marks) >= 2 and any(m in _VI_TONES for m in marks):
        return True
    return w.lower() in _VI_WORDS


def _maybe_vi_word(w: str) -> bool:
    """Could be Vietnamese: a syllable shape after removing tone marks."""
    base = ''.join(c for c in unicodedata.normalize('NFD', w.lower()) if c not in _VI_TONES)
    return bool(_VI_SYLLABLE.match(unicodedata.normalize('NFC', base)))


def _vietnamese(text: str) -> bool:
    words = [w for w in _WORD.findall(text) if len(w) > 1 or w.lower() in ('à', 'ở', 'ừ')]
    if not words:
        return False
    n = len(words)
    sure = sum(_is_vi_word(w) for w in words)
    maybe = sum(not _is_vi_word(w) and _maybe_vi_word(w) for w in words)
    if sure < 1 or sure < 0.2 * n:
        return False
    # many sure words and no English grammar words: a Vietnamese line with English terms
    if sure >= 0.4 * n and not any(w.lower() in _EN_FUNCTION for w in _WORD.findall(text)):
        return True
    return sure + maybe >= 0.5 * n


def _script_share(text: str, pred) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(map(pred, letters)) / len(letters) if letters else 0.0


def _cjk(c: str) -> bool:
    return '一' <= c <= '鿿' or '㐀' <= c <= '䶿'


def _kana(c: str) -> bool:
    return '぀' <= c <= 'ヿ'


def _hangul(c: str) -> bool:
    return '가' <= c <= '힯' or 'ᄀ' <= c <= 'ᇿ'


def _cyrillic(c: str) -> bool:
    return 'Ѐ' <= c <= 'ӿ'


_CHECKS = {
    'Tiếng Việt': _vietnamese,
    '日本語': lambda t: _script_share(t, lambda c: _cjk(c) or _kana(c)) >= 0.6,
    '简体中文': lambda t: _script_share(t, _cjk) >= 0.6,
    '繁體中文': lambda t: _script_share(t, _cjk) >= 0.6,
    '한국어': lambda t: _script_share(t, _hangul) >= 0.6,
    'русский язык': lambda t: _script_share(t, _cyrillic) >= 0.6,
}


def nothing_to_translate(text: str) -> bool:
    """No word of two or more letters: bullets, page numbers, panel letters ("A", "(B)").

    >>> [nothing_to_translate(t) for t in ('•', '136', '(B)', 'A', '9.5', 'vein', 'Hình 9.5')]
    [True, True, True, True, True, False, False]
    """
    words = _WORD.findall(text or '')
    # one CJK/Thai... character is a word (Latin Extended Additional, e.g. 'ị', is not)
    if any(c > 'ɏ' and not 'Ḁ' <= c <= 'ỿ' for w in words for c in w):
        return False
    return not any(len(w) >= 2 for w in words)


def clearly_foreign(text: str, lang: str) -> bool:
    """On a page mostly in ``lang`` already: is ``text`` clearly NOT in ``lang``? Broken
    OCR of target-language text ('- quay -J I', 'Gäy .xuung') must stay as it is: erasing
    the correct glyphs to draw the garbage back is worse than leaving an English label.

    >>> [clearly_foreign(t, 'Tiếng Việt') for t in ('Internal jugular vein', 'Right atrium', 'Subclavian vein')]
    [True, True, True]
    >>> [clearly_foreign(t, 'Tiếng Việt') for t in ('- quay -J I', 'Gäy .xuung Idüi kin', 'Can xtrcmg cimg Lién xuon')]
    [False, False, False]

    A bracketed source-language gloss after a term does not make the term foreign:

    >>> clearly_foreign('3.1.2. Nhàn bên sau (lateral posterior nucleus - LP)', 'Tiếng Việt')
    False
    >>> clearly_foreign('Lateral posterior nucleus (LP)', 'Tiếng Việt')
    True
    """
    if lang != 'Tiếng Việt':   # other targets have their own script: anything else is foreign
        return not already_in_language(text, lang)
    bare = _GLOSS.sub(' ', text)
    if bare != text and any(len(w) > 1 for w in _WORD.findall(bare)):
        text = bare
    words = [w for w in _WORD.findall(text) if len(w) > 1]
    if not words:
        return False
    eng = sum(w.isascii() and not _maybe_vi_word(w) for w in words)
    return eng >= 0.5 * len(words) and any(len(w) >= 4 and w.isascii() and not _maybe_vi_word(w) for w in words)


def already_in_language(text: str, lang: str) -> bool:
    """True when ``text`` is clearly written in ``lang`` (a display name, see LANGUAGES).
    Languages without a distinctive script (English, French...) always give False."""
    check = _CHECKS.get(lang)
    if not (check and text and text.strip()):
        return False
    if check(text):
        return True
    # a target-language term followed by its source-language gloss in brackets is
    # written on purpose: "Nhân bên lưng (lateral dorsal nucleus - LD)"
    bare = _GLOSS.sub(' ', text)
    return bare != text and bool(_WORD.findall(bare)) and check(bare)


_GLOSS = re.compile(r'[(\[][^)\]]*(?:[)\]]|$)')

