"""Yandex.Browser translation endpoint, keyless (port of BT ``trans_yandex_foswly.py``, itself
from the TypeScript library https://github.com/FOSWLY/translate). One request per input.

Changes vs BT: only the Yandex.Browser service is kept. BT's other two did not work here
(December 2026): Yandex.Cloud without a key answers HTTP 419 "CSRF token is missing" (with a key
it is the paid Cloud API), and Microsoft Edge's token endpoint answers 404. A failed input
raises instead of being translated to "[ERROR: ...]" (that text would be drawn into the PDF).
"""
import json
from typing import List

import requests

from .base import LOGGER, BaseTranslator, ProviderError, register_translator

API_URL = 'https://browser.translate.yandex.net/api/v1/tr.json/translate'
HEADERS = {'Content-Type': 'application/x-www-form-urlencoded',
           'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like '
                         'Gecko) Chrome/126.0.0.0 YaBrowser/24.7.0.0 Safari/537.36'}


@register_translator('yandex_foswly')
class YandexFOSWLYTranslator(BaseTranslator):
    params = {
        'delay': 0.1,
        'description': 'Yandex.Browser translation endpoint (FOSWLY), no key.',
    }

    def _setup_translator(self):
        self.lang_map.update({
            'Auto': 'auto', 'English': 'en', 'Tiếng Việt': 'vi', '日本語': 'ja', '简体中文': 'zh', '繁體中文': 'zh-TW',
            '한국어': 'ko', 'Français': 'fr', 'Deutsch': 'de', 'Español': 'es', 'русский язык': 'ru', 'čeština': 'cs',
            'Nederlands': 'nl', 'magyar nyelv': 'hu', 'Italiano': 'it', 'Polski': 'pl', 'Português': 'pt',
            'Brazilian Portuguese': 'pt', 'limba română': 'ro', 'Türk dili': 'tr', 'украї́нська мо́ва': 'uk',
            'Thai': 'th', 'Arabic': 'ar', 'Hindi': 'hi', 'Malayalam': 'ml', 'Tamil': 'ta'})
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    def _request(self, text: str, lang: str) -> str:
        try:
            r = self.session.get(API_URL, timeout=15,
                                 params={'srv': 'browser_video_translation', 'lang': lang, 'text': text, 'format': 'plain'})
        except requests.RequestException as e:
            raise ProviderError(f'Yandex.Browser: request failed: {e}') from e
        if r.status_code != 200:
            raise ProviderError(f'Yandex.Browser: HTTP {r.status_code} {r.reason}: {r.text[:200]}')
        try:
            res = r.json()
        except json.JSONDecodeError:
            raise ProviderError(f'Yandex.Browser: invalid JSON: {r.text[:200]}')
        if res.get('code') == 200 and res.get('text'):
            return res['text'][0]
        raise ProviderError(f"Yandex.Browser: {res.get('message', 'API error')}")

    def _translate(self, src_list: List[str]) -> List[str]:
        src = self.lang_map.get(self.lang_source, 'auto')
        tgt = self.lang_map.get(self.lang_target, 'en')
        lang = f'{src}-{tgt}' if src != 'auto' else tgt
        out = []
        for text in src_list:
            if not text.strip():
                out.append(text)
                continue
            self.wait_delay()
            try:
                out.append(self._request(text, lang))
            except ProviderError as e:
                LOGGER.error(f'Yandex.Browser translation error: {e}')
                raise
        return out
