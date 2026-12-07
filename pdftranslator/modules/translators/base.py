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
        from pdftranslator.utils.ocrfix import fix_ocr_text
        inputs = [fix_ocr_text(b.translation_input(), self.lang_source) if b.source in ('pdf_hidden', 'image')
                  else b.translation_input() for b in todo]
        try:
            res = self.translate(inputs)
        except ModuleRunError:
            raise
        except Exception as e:
            raise ModuleRunError(f'{self.name}: {e}') from e
        for b, t, src in zip(todo, res, inputs):
            # providers slip in zero-width characters (Google: 'Dự kiến ​​cuộc')
            b.translation = _ZERO_WIDTH.sub('', t or '').strip()
            if self.keep_unchanged and b.keep_original != 'never' and b.translation and same_text(b.translation, src):
                # names, codes, 'W.A.MOZART': redrawing them only loses the original look
                b.translation, b.keep_original = '', 'same'
            if b.fit_state != 'manual':
                b.fit_state = 'none'
        return len(todo)
