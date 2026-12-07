"""Papago web translator (port of BT ``trans_papago.py``, after manga-image-translator):
Naver's keyless web endpoint, one request per input. The endpoint is unofficial and may
refuse requests; errors are raised (BT: ``raise_for_status``)."""
import urllib.request
from typing import List

import requests

from .base import BaseTranslator, ProviderError, register_translator, request_with_retries

PAPAGO_URL = 'https://papago.naver.com/api/text/translation'


@register_translator('papago')
class PapagoTranslator(BaseTranslator):
    params = {'delay': 0.0, 'description': 'Papago (Naver web endpoint, no key; unofficial).'}

    def _setup_translator(self):
        self.lang_map.update({
            '简体中文': 'zh-CN', '繁體中文': 'zh-TW', '日本語': 'ja', 'English': 'en', '한국어': 'ko', 'Tiếng Việt': 'vi',
            'Français': 'fr', 'Deutsch': 'de', 'Italiano': 'it', 'Português': 'pt', 'русский язык': 'ru',
            'Español': 'es', 'Arabic': 'ar', 'Malayalam': 'ml', 'Tamil': 'ta', 'Hindi': 'hi', 'Thai': 'th'})

    def _translate(self, src_list: List[str]) -> List[str]:
        headers = {
            'Accept': 'application/json, text/plain, */*', 'Accept-Language': 'en',
            'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
            'Origin': 'https://papago.naver.com', 'Referer': 'https://papago.naver.com/',
        }
        proxies = urllib.request.getproxies()
        out = []
        for text in src_list:
            if not text.strip():
                out.append('')
                continue
            data = {'source': self.lang_map[self.lang_source], 'target': self.lang_map[self.lang_target],
                    'text': text, 'dict': 'false', 'useGlossary': 'false', 'honorific': 'false'}
            r = request_with_retries(lambda: requests.post(PAPAGO_URL, data=data, headers=headers, proxies=proxies,
                                                           timeout=30), what='Papago')
            try:
                out.append(str(r.json()['translatedText']))
            except Exception:
                raise ProviderError(f'Papago returned an unexpected reply: {r.text[:300]}')
            self.wait_delay()
        return out
