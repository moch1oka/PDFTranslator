"""Translator base (BT ``modules/translators/base.py``).

Kept contract: ``_setup_translator()`` fills ``lang_map`` (display name -> provider code),
``_translate(List[str]) -> List[str]`` of the same length. Languages are display names
(``'English'``, ``'Tiếng Việt'``). Input per block is ``translation_input()`` (source lines
joined only for the translator, spec 3.1). Errors are raised, never turned into ''.
"""
from __future__ import annotations

import re
import time
from typing import Dict, List

from pdftranslator.utils.registry import Registry
from pdftranslator.utils.textblock import PdfTextBlock

from ..base import BaseModule, LOGGER
from ..exceptions import ModuleRunError

TRANSLATORS = Registry('translators')

# display names, as BT ``LANGMAP_GLOBAL`` (each translator maps the ones it supports)
LANGUAGES = ['English', 'Tiếng Việt', '日本語', '简体中文', '繁體中文', '한국어', 'Français', 'Deutsch', 'Español',
             'русский язык', 'čeština', 'Nederlands', 'magyar nyelv', 'Italiano', 'Polski', 'Português',
             'Brazilian Portuguese', 'limba română', 'Türk dili', 'украї́нська мо́ва', 'Thai', 'Arabic', 'Hindi',
             'Malayalam', 'Tamil']

USER_AGENT_BROWSER = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
                      'Chrome/126.0.0.0 Safari/537.36')


class ProviderError(Exception):
    """A translation service answered with an error or an unusable reply."""


class MissingTranslatorParams(ProviderError):
    """A required parameter (API key, token, URL...) is empty."""


def require_param(module, key: str, what: str = '') -> str:
    """Value of a string param, or ``MissingTranslatorParams`` naming it when it is empty.

    >>> class M:
    ...     name = 'demo'
    ...     def get_param_value(self, k): return {'token': ' ', 'url': 'x'}[k]
    >>> require_param(M(), 'url')
    'x'
    >>> try:
    ...     require_param(M(), 'token', 'API token')
    ... except MissingTranslatorParams as e:
    ...     print(e)
    demo: API token is empty (set it in the translator settings).
    """
    v = str(module.get_param_value(key) or '').strip()
    if not v:
        raise MissingTranslatorParams(f'{module.name}: {what or key} is empty (set it in the translator settings).')
    return v


def request_with_retries(do_request, retries: int = 3, what: str = 'request', sleep=time.sleep):
    """Call ``do_request()`` (returns a ``requests.Response``) and retry transient failures:
    connection errors, HTTP 429 and 5xx (2, 6, 18 s apart). Other HTTP errors are raised at
    once as ``ProviderError``.

    >>> class R:
    ...     def __init__(self, c): self.status_code, self.text = c, 'err'
    >>> seq = [R(503), R(200)]
    >>> request_with_retries(lambda: seq.pop(0), sleep=lambda s: None).status_code
    200
    >>> try:
    ...     request_with_retries(lambda: R(401), sleep=lambda s: None, what='DeepLX')
    ... except ProviderError as e:
    ...     print(e)
    DeepLX: HTTP 401: err
    """
    import requests
    retries = max(0, int(retries))
    for attempt in range(retries + 1):
        last = attempt == retries
        try:
            r = do_request()
        except requests.RequestException as e:
            if last:
                raise ProviderError(f'{what} failed: {e}') from e
        else:
            if r.status_code < 400:
                return r
            if last or not (r.status_code == 429 or r.status_code >= 500):
                raise ProviderError(f'{what}: HTTP {r.status_code}: {r.text[:300]}')
        sleep(min(30.0, 2.0 * 3 ** attempt))


def register_translator(name: str):
    def deco(cls):
        cls._registry_key = name
        TRANSLATORS.register_module(name)(cls)
        return cls
    return deco


class InvalidSourceOrTargetLanguage(Exception):
    pass


_ZERO_WIDTH = re.compile('[​‌‍⁠﻿]')


def keep_numbering(src: str, out: str) -> str:
    """The source's item number as it was: translators turn "4 It ..." into "4. Việc ...",
    so items of one list came out numbered two ways.

    >>> keep_numbering('4 It ____ to get to work.', '4. Việc _____ đi làm.')
    '4 Việc _____ đi làm.'
    >>> keep_numbering('4. It is', '4. Nó là'), keep_numbering('4 It', '4 Nó')
    ('4. Nó là', '4 Nó')

    and the other way, a dot the translator dropped (m2m100: "3.6. Movements" -> "3.6 Các"):

    >>> keep_numbering('3.6. Movements of the joints', '3.6 Các chuyển động của các khớp')
    '3.6. Các chuyển động của các khớp'
    >>> keep_numbering('3.6 Movements', '3.6. Các'), keep_numbering('1756 to 1791', '1756. đến')
    ('3.6 Các', '1756. đến')
    """
    m = re.match(r'(\d{1,3}(?:\.\d{1,3})*)(\.?)\s', src or '')
    if not m:
        return out
    num, dot = m.groups()
    if not dot and re.match(re.escape(num) + r'\.\s', out):
        return num + out[len(num) + 1:]
    if dot and re.match(re.escape(num) + r'\s', out):
        return num + '.' + out[len(num):]
    return out


_PAIR = re.compile(r"([A-Za-z'-]+) +([A-Za-z'-]+)")
_ARROW_PAIR = re.compile(r"[A-Za-z'-]+ → [A-Za-z'-]+")


def restore_list_arrows(blocks: List[PdfTextBlock], texts: List[str]) -> None:
    """A list of word pairs with arrows ("write → wrote", "shut → shut") whose OCR layer lost
    the arrow of some rows ("see saw", "go went"): two words in a row of that list (same
    left edge, a line or two from a row with an arrow) get it back - "see saw" alone is a
    "seesaw". ``texts`` (the blocks' cleaned texts) are changed in place.

    >>> mk = lambda y: PdfTextBlock([137, y, 240, y + 18], source='pdf_hidden', font_size=13.3)
    >>> bs = [mk(453), mk(471), mk(490), mk(509), mk(600)]
    >>> ts = ['write → wrote', 'see saw', 'go went', 'shut → shut', 'Good idea']
    >>> restore_list_arrows(bs, ts); ts
    ['write → wrote', 'see → saw', 'go → went', 'shut → shut', 'Good idea']
    """
    for _ in range(2):   # a row two away from an arrow row, through a restored one
        for i, (b, t) in enumerate(zip(blocks, texts)):
            m = _PAIR.fullmatch(t.strip())
            if not m:
                continue
            fs = b.font_size or 10.0
            if any(j != i and _ARROW_PAIR.fullmatch(texts[j].strip()) and abs(o.x0 - b.x0) <= 0.3 * fs
                   and abs(o.y0 - b.y0) <= 2.6 * fs for j, o in enumerate(blocks)):
                texts[i] = f'{m.group(1)} → {m.group(2)}'


_EDGE_OPEN = '([{<|'
_EDGE_CLOSE = ')]}>|~'


def strip_bubble_edges(text: str, bubble: bool = True) -> str:
    """Text of a speech bubble without the outline the OCR layer read as brackets at its
    ends ("(Why are you visiting the country?>", "(How long do you intend to stay?~").
    Outside a found bubble (``bubble`` False) only the unmistakable ends: ">", "~", "|"
    after the end of a sentence, and an opening "(" never closed.

    >>> strip_bubble_edges('(Why are you visiting the country?>')
    'Why are you visiting the country?'
    >>> strip_bubble_edges('(How long do you intend to stay?~'), strip_bubble_edges('Hi (again)')
    ('How long do you intend to stay?', 'Hi (again)')
    >>> strip_bubble_edges("We're on holiday.)"), strip_bubble_edges("We're on holiday.)", False)
    ("We're on holiday.", "We're on holiday.)")
    >>> strip_bubble_edges('(How long do you intend to stay?~', False), strip_bubble_edges('(see p. 3)', False)
    ('How long do you intend to stay?', '(see p. 3)')
    >>> strip_bubble_edges('< Reported speech', False)
    'Reported speech'
    """
    t = text.strip()
    if len(t) < 3:
        return t
    if not bubble:
        if t[0] in '<|' and t[1] == ' ' and t[2:3].isupper():   # the edge of a tab ("< Reported speech")
            t = t[2:]
        if t[-1] in '>~|' and t[-2] in '.?!':
            t = t[:-1].rstrip()
            if t[0] == '(' and ')' not in t:
                t = t[1:].lstrip()
        return t
    opened = t[0] in _EDGE_OPEN
    closed = t[-1] in _EDGE_CLOSE and (t[-2] in '.?!' or t[-1] in '>~|')
    if opened and (closed or t[0] != '(' or ')' not in t):
        t = t[1:].lstrip()
    if closed and (t[-1] != ')' or t.count('(') < t.count(')')):
        t = t[:-1].rstrip()
    return t


def symbol_junk(src: str) -> bool:
    """A tab or badge OCR could not read: one word at most among symbol scraps
    (". ''• ·- ·: .. 137.-. .. - Unit"). Redrawn, it wipes the tab for "Đơn vị" in junk.
    Dotted blanks are no scraps.

    >>> symbol_junk(". ''• ·- ·: .. 137.-. .. - Unit"), symbol_junk('You ask: .. .. .H.~Y.e HO.(A')
    (True, False)
    >>> symbol_junk('Unit 137'), symbol_junk('2 ...... ........ (holiday)')
    (False, False)
    """
    toks = (src or '').split()
    words = [t for t in toks if re.search(r'[^\W\d_]{2,}', t)]
    junk = [t for t in toks if re.fullmatch(r'[^\w\s]+', t) and set(t) - set('.…_')]
    return len(words) <= 1 and len(junk) >= 3


def drop_leader_stub(src: str, out: str) -> str:
    """A block cut off where the next one begins (an answer written on the dotted line) ends
    with a stub of that line (" .."): the stub only makes the translation longer than the room
    up to the answer ("Bạn đã tìm thấy..." no longer fits before "the books").
    A real blank (a long run) or an ellipsis glued to a word stays.

    >>> drop_leader_stub('Did you find ..', 'Bạn đã tìm thấy...')
    'Bạn đã tìm thấy'
    >>> drop_leader_stub('The museum ......................', 'Bảo tàng ....................')
    'Bảo tàng ....................'
    >>> drop_leader_stub('I wonder...', 'Tôi tự hỏi...')
    'Tôi tự hỏi...'
    """
    if re.search(r'\s[.\s]{0,3}\.$', src) and re.search(r'\w\s?\.{2,3}$', out) and \
            len(re.search(r'[.\s]*$', src).group().replace(' ', '')) <= 3:
        return out.rstrip('. ')
    return out


_SCRIPTS = ('CJK', 'HANGUL', 'HIRAGANA', 'KATAKANA', 'CYRILLIC', 'ARABIC', 'THAI', 'HEBREW', 'DEVANAGARI',
            'GREEK', 'ARMENIAN', 'GEORGIAN', 'BENGALI', 'TAMIL')


def stray_script(src: str, out: str, target: str = 'Tiếng Việt') -> str:
    """Letters of another script the translation has and the source does not (Google
    answered "infinitive" with "động từ nguyên형"). '' when there are none or the target
    language itself uses such a script.

    >>> stray_script('infinitive', 'động từ nguyên형'), stray_script('α-actin', 'α-actin cơ')
    ('형', '')
    """
    import unicodedata
    if target not in ('Tiếng Việt', 'English', 'Français', 'Deutsch', 'Español', 'Italiano', 'Polski', 'Português',
                      'Brazilian Portuguese', 'Nederlands', 'čeština', 'magyar nyelv', 'limba română', 'Türk dili'):
        return ''
    have = set(src or '')
    bad = []
    for c in out or '':
        if c.isalpha() and c not in have and unicodedata.name(c, '').startswith(_SCRIPTS):
            bad.append(c)
    return ''.join(dict.fromkeys(bad))


def same_text(a: str, b: str) -> bool:
    """Equal up to case, spaces and punctuation.

    >>> same_text('WAMOZART', 'W.A. MOZART'), same_text('PICC', 'picc'), same_text('Unit', 'Bài')
    (True, True, False)
    """
    norm = lambda s: ''.join(c for c in s.casefold() if c.isalnum())  # noqa: E731
    return norm(a) == norm(b) and bool(norm(a))


class BaseTranslator(BaseModule):
    max_chars_per_request = 4000
    keep_unchanged = True  # a translation equal to its source keeps the original glyphs
    # how inline styles (bold, italic...) travel through the translator: 'html' (input is a
    # richtext.Html string, reply is HTML), 'markdown', or None (plain text only)
    markup_format = None

    def __init__(self, lang_source: str = 'English', lang_target: str = 'Tiếng Việt', **params):
        super().__init__(**params)
        self.lang_map: Dict[str, str] = {}
        self.lang_source = lang_source
        self.lang_target = lang_target
        # (project, page index) of the blocks being translated; LLM translators use the page
        # image and the run's earlier pages as context. None outside the pipeline.
        self.page_context = None
        self._setup_translator()

    def _setup_translator(self) -> None:
        pass

    def set_languages(self, src: str, tgt: str) -> None:
        self.lang_source, self.lang_target = src, tgt

    @property
    def supported_src_list(self) -> List[str]:
        return [k for k in self.lang_map if k != 'Auto']

    @property
    def supported_tgt_list(self) -> List[str]:
        return [k for k in self.lang_map if k != 'Auto']

    def check_languages(self) -> None:
        if self.lang_map and (self.lang_source not in self.supported_src_list
                              or self.lang_target not in self.supported_tgt_list):
            raise InvalidSourceOrTargetLanguage(
                f'{self.name} does not support {self.lang_source} -> {self.lang_target} '
                f'(sources: {", ".join(self.supported_src_list)}; targets: {", ".join(self.supported_tgt_list)})')

    def delay(self) -> float:
        """The ``delay`` param (seconds between requests), 0 when absent or invalid (BT)."""
        try:
            return max(0.0, float(self.get_param_value('delay'))) if 'delay' in (self.params or {}) else 0.0
        except (TypeError, ValueError):
            return 0.0

    def wait_delay(self) -> None:
        d = self.delay()
        if d > 0:
            time.sleep(d)

    def _translate(self, src_list: List[str]) -> List[str]:
        raise NotImplementedError

    def translate(self, src_list: List[str]) -> List[str]:
        if not self.all_model_loaded():
            self.load_model()
        else:
            # translators without a model never call load_model: install their packages here
            self.prepare()
        self.check_languages()
        out: List[str] = []
        batch: List[str] = []
        size = 0
        for s in src_list + [None]:
            if s is None or (batch and size + len(s) > self.max_chars_per_request):
                if batch:
                    res = self._translate(batch)
                    if len(res) != len(batch):
                        raise ModuleRunError(f'{self.name}: got {len(res)} translations for {len(batch)} inputs')
                    out.extend(res)
                batch, size = [], 0
            if s is not None:
                batch.append(s)
                size += len(s)
            if self.stop_requested():
                raise ModuleRunError('stopped')
        return out

    def translate_blocks(self, blocks: List[PdfTextBlock], stop_event=None, proj=None, page_idx=None) -> int:
        """Translate blocks that have source text; matched by object (``id`` stable).
        ``proj`` / ``page_idx`` name the page for translators that use page context."""
        self.set_stop_event(stop_event)
        self.page_context = (proj, page_idx) if proj is not None and page_idx is not None else None
        for b in blocks:
            if b.keeps_original and not b.locked:
                b.translation = ''
        todo = [b for b in blocks if b.has_text() and not b.locked and not b.keeps_original]
        if not todo:
            return 0
        from pdftranslator.utils.ocrfix import (BLANK_TOKENS, count_blank_tokens, fix_ocr_text, ocr_garbled,
                                                protect_blanks, restore_blanks)
        from pdftranslator.utils import richtext as rt
        fixed, inputs, blanks, raws, styled = [], [], [], [], []
        for b in todo:
            sp = b.translation_input_spans() if b.has_styles() else None
            s = rt.to_plain(sp) if sp is not None else b.translation_input()
            styled.append(sp if sp and rt.has_styles(sp) else None)
            if b.source in ('pdf_hidden', 'image'):
                s = strip_bubble_edges(s, bool(b.bubble and b.bubble.get('round')))
            raws.append(s)
            if b.source in ('pdf_hidden', 'image'):
                s = fix_ocr_text(s, self.lang_source)
            fixed.append(s)
        restore_list_arrows(todo, fixed)
        # inline styles go to the translator as HTML (Google keeps the tags on the right
        # words) or markdown (LLMs); a translator without markup only keeps a style shared
        # by the whole block
        plains, fmts, holders = [], [], []
        for s, sp in zip(fixed, styled):
            s, bl = protect_blanks(s)
            plains.append(s)
            blanks.append(bl)
            fmt, ph = None, []
            if sp is not None:
                sp = rt.remap_styles(sp, s)
                fmt = self.markup_format if rt.has_styles(sp) else None
                if fmt == 'html':
                    s, ph = rt.to_html(sp)
                elif fmt == 'markdown':
                    s = rt.to_markdown(sp)
                else:
                    u = rt.uniform_style(sp)
                    ph = [[rt.Span('', u)]] if u is not None and not u.plain else []
            inputs.append(s)
            fmts.append(fmt)
            holders.append(ph)

        def run(batch):
            try:
                return list(self.translate(batch))
            except ModuleRunError:
                raise
            except Exception as e:
                raise ModuleRunError(f'{self.name}: {e}') from e
        res = run(inputs)
        # a blank the translator filled in or dropped: again with the next placeholder
        for token in BLANK_TOKENS[1:]:
            lost = [i for i, (t, bl) in enumerate(zip(res, blanks)) if bl and count_blank_tokens(t) < len(bl)]
            if not lost:
                break
            again = run([protect_blanks(fixed[i], token)[0] for i in lost])
            for i, t in zip(lost, again):
                if count_blank_tokens(t) > count_blank_tokens(res[i]):
                    res[i] = t
                    if fmts[i]:   # asked again in plain text: the styles are lost
                        fmts[i], holders[i] = None, []
        # letters of a stray script ("nguyên형"): ask once more, else drop them
        odd = [i for i, (s, t) in enumerate(zip(inputs, res)) if stray_script(s, t, self.lang_target)]
        if odd:
            again = run([inputs[i] for i in odd])
            for i, t in zip(odd, again):
                if not stray_script(inputs[i], t, self.lang_target):
                    res[i] = t
                else:
                    bad = set(stray_script(inputs[i], res[i], self.lang_target))
                    res[i] = ' '.join(''.join(c for c in res[i] if c not in bad).split())
        ascii_only = self.lang_source == 'English'
        from pdftranslator.utils.ocrfix import garbage_token, garbled_share
        for b, t, src, bl, fx, raw, fmt, ph in zip(todo, res, plains, blanks, fixed, raws, fmts, holders):
            b.markup = ''
            out_sp = None
            if fmt == 'html':
                out_sp = rt.from_html(t or '', ph)
            elif fmt == 'markdown':
                out_sp = rt.parse_markdown(t or '')
            elif ph:   # one style over the whole block, translator without markup
                out_sp = [rt.Span(t or '', ph[0][0].style)]
            if out_sp is not None:
                t = rt.to_plain(out_sp)
            # providers slip in zero-width characters (Google: 'Dự kiến ​​cuộc')
            b.translation = keep_numbering(src, restore_blanks(_ZERO_WIDTH.sub('', t or '').strip(), bl))
            if b.keep_original != 'never' and (b.source == 'image' or b.role == 'figure_label') \
                    and (ocr_garbled(fx, b.translation, ascii_only)
                         # handwriting read as a label ("I hwyen)b used computer"): its scraps
                         # became blanks in ``fx``, the label itself is no label
                         or (ascii_only and any(garbage_token(w) for w in raw.split()))):
                # a label OCR could not read ('P4t lower'): nonsense drawn over the figure is
                # worse than the original English
                b.translation, b.keep_original = '', 'unreadable'
                if b.fit_state != 'manual':
                    b.fit_state = 'none'
                continue
            if ascii_only and b.keep_original != 'never' and b.source in ('pdf_hidden', 'image') \
                    and (garbled_share(fx) >= 0.5 and len(fx.split()) >= 3 or symbol_junk(raw)):
                # a line of a scan mostly handwriting read as print: the page as it is beats
                # a translation of scraps ("1 bạn nghe h wltloJ ... t ey")
                b.translation, b.keep_original = '', 'unreadable'
                if b.fit_state != 'manual':
                    b.fit_state = 'none'
                continue
            if b.is_word_list():
                b.translation = b.split_word_list(b.translation)
            b.translation = drop_leader_stub(raw, b.translation)
            if self.keep_unchanged and b.keep_original != 'never' and b.translation and same_text(b.translation, src):
                # names, codes, 'W.A.MOZART': redrawing them only loses the original look
                b.translation, b.keep_original = '', 'same'
            if out_sp is not None and b.translation:
                sp = rt.remap_styles(out_sp, b.translation)
                if rt.has_styles(sp):
                    b.translation, b.markup = rt.to_markdown(sp), 'md'
            if b.fit_state != 'manual':
                b.fit_state = 'none'
        return len(todo)
