"""Shared plumbing of the cloud OCR modules (Google Lens, Bing), after moch1oka/ocr-sub-cloud:

- the language hint follows the project's source language (Translator settings);
- one keep-alive HTTP session per worker thread (no TLS handshake per line);
- retries with backoff on 429 / 5xx / network errors, an error message otherwise.

OCRBase.run_ocr sends the lines of a page in parallel (the module's ``threads`` param), so
these helpers must be thread safe."""
from __future__ import annotations

import threading
import time
from typing import Callable, Dict, NamedTuple, Optional, Tuple

from ..exceptions import ModuleRunError


class CloudLang(NamedTuple):
    lens_lang: str
    lens_region: str
    bing_setlang: str
    bing_mkt: str


# app language name (translators.base.LANGUAGES) -> hints of the cloud services
LANGS: Dict[str, CloudLang] = {
    'English': CloudLang('en', 'US', 'en', 'en-US'),
    'Tiếng Việt': CloudLang('vi', 'VN', 'vi', 'vi-VN'),
    '日本語': CloudLang('ja', 'JP', 'ja', 'ja-JP'),
    '简体中文': CloudLang('zh-CN', 'CN', 'zh-Hans', 'zh-CN'),
    '繁體中文': CloudLang('zh-TW', 'TW', 'zh-Hant', 'zh-TW'),
    '한국어': CloudLang('ko', 'KR', 'ko', 'ko-KR'),
    'Français': CloudLang('fr', 'FR', 'fr', 'fr-FR'),
    'Deutsch': CloudLang('de', 'DE', 'de', 'de-DE'),
    'Español': CloudLang('es', 'ES', 'es', 'es-ES'),
    'русский язык': CloudLang('ru', 'RU', 'ru', 'ru-RU'),
    'čeština': CloudLang('cs', 'CZ', 'cs', 'cs-CZ'),
    'Nederlands': CloudLang('nl', 'NL', 'nl', 'nl-NL'),
    'magyar nyelv': CloudLang('hu', 'HU', 'hu', 'hu-HU'),
    'Italiano': CloudLang('it', 'IT', 'it', 'it-IT'),
    'Polski': CloudLang('pl', 'PL', 'pl', 'pl-PL'),
    'Português': CloudLang('pt', 'PT', 'pt', 'pt-PT'),
    'Brazilian Portuguese': CloudLang('pt', 'BR', 'pt-BR', 'pt-BR'),
    'limba română': CloudLang('ro', 'RO', 'ro', 'ro-RO'),
    'Türk dili': CloudLang('tr', 'TR', 'tr', 'tr-TR'),
    'украї́нська мо́ва': CloudLang('uk', 'UA', 'uk', 'uk-UA'),
    'Thai': CloudLang('th', 'TH', 'th', 'th-TH'),
    'Arabic': CloudLang('ar', 'SA', 'ar', 'ar-SA'),
    'Hindi': CloudLang('hi', 'IN', 'hi', 'hi-IN'),
    'Malayalam': CloudLang('ml', 'IN', 'ml', 'ml-IN'),
    'Tamil': CloudLang('ta', 'IN', 'ta', 'ta-IN'),
}


def cloud_lang(setting: str = 'auto') -> CloudLang:
    """Hints for ``setting``: 'auto' (the project's source language), an app language name or
    a code such as 'ja'. Unknown -> English.

    >>> cloud_lang('Tiếng Việt').lens_region, cloud_lang('ja').bing_mkt, cloud_lang('xx').lens_lang
    ('VN', 'ja-JP', 'en')
    """
    s = (setting or 'auto').strip()
    if s.lower() == 'auto':
        try:
            from pdftranslator.utils.config import pcfg
            s = pcfg.module.translate_source
        except Exception:
            s = 'English'
    if s in LANGS:
        return LANGS[s]
    for v in LANGS.values():
        if s.lower() in (v.lens_lang.lower(), v.bing_setlang.lower()):
            return v
    return LANGS['English']


class SessionPool:
    """One session per thread, made by ``factory`` (requests or curl_cffi)."""

    def __init__(self, factory: Callable[[], object]):
        self._factory = factory
        self._local = threading.local()

    def get(self):
        s = getattr(self._local, 'session', None)
        if s is None:
            s = self._local.session = self._factory()
        return s


class Spacing:
    """Minimum time between the starts of two requests, across threads (the ``delay`` param;
    0 = none)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self, delay: float) -> None:
        if delay <= 0:
            return
        with self._lock:
            now = time.time()
            if now - self._last < delay:
                time.sleep(delay - (now - self._last))
            self._last = time.time()


def post_with_retry(session, url: str, name: str, attempts: int = 3, ok: Tuple[int, ...] = (200,),
                    stop: Optional[Callable[[], bool]] = None, **kwargs):
    """POST with backoff on 429 / 5xx / network errors; raises ModuleRunError with the reason
    when every attempt failed or the answer is a client error (the API changed, a bad image)."""
    last = ''
    for k in range(attempts):
        if stop is not None and stop():
            raise ModuleRunError('stopped')
        try:
            r = session.post(url, **kwargs)
        except Exception as e:
            last = f'{type(e).__name__}: {e}'
        else:
            if r.status_code in ok:
                return r
            last = f'HTTP {r.status_code}'
            if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                break
        if k < attempts - 1:
            time.sleep((1.0 if last == 'HTTP 429' else 0.5) * (k + 1))
    raise ModuleRunError(f'{name}: request failed ({last})')
