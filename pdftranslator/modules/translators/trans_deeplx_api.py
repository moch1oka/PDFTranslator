"""DeepLX / DLX API (port of BT ``trans_deeplx_api.py``): a self-hosted DeepL proxy
(https://github.com/OwO-Network/DLX, renamed from DeepLX in 2026). With ``auto start`` a
local URL with no server gets the bundled Windows build (``deeplx_server.py``);
``tools/start_deeplx.ps1`` starts it by hand.

Changes vs BT: inputs go as one array per request (DLX >= 1.3 answers a position-aligned
array; the anonymous limit is 1500 characters per request, hence ``max_chars_per_request``);
a server that answers an array with something else (older DeepLX) gets one request per
input, as BT did. The real source language is sent instead of ``auto``; an optional access
token (``-token``) is sent as a Bearer header; failures raise instead of giving ''.
"""
from typing import List

import requests

from .base import BaseTranslator, ProviderError, register_translator, request_with_retries, require_param
from .deeplx_server import ensure_server


@register_translator('deeplx_api')
class DeepLXTranslator(BaseTranslator):
    max_chars_per_request = 1400  # DLX anonymous limit: 1500 UTF-16 units for the whole request
    params = {
        'api_url': {'value': 'http://127.0.0.1:1188/translate', 'display_name': 'API URL',
                    'description': 'DeepLX/DLX endpoint; run tools/start_deeplx.ps1 for the local one.'},
        'token': {'type': 'secret', 'value': '', 'display_name': 'Access token (optional)'},
        'auto start': {'type': 'checkbox', 'value': True, 'display_name': 'Start the bundled DeepLX if needed',
                       'description': 'For a 127.0.0.1/localhost URL with no server: run tools/deeplx (Windows), '
                                      'listening on 127.0.0.1 only; stopped when the program exits.'},
        'proxy': {'value': '', 'display_name': 'Proxy for the started DeepLX (optional)'},
        'delay': 0.0,
        'description': 'DeepLX / DLX (self-hosted DeepL endpoint).',
    }

    def _setup_translator(self):
        self.lang_map.update({
            '简体中文': 'zh', '日本語': 'ja', 'English': 'en', '한국어': 'ko', 'Tiếng Việt': 'vi', 'čeština': 'cs',
            'Nederlands': 'nl', 'Français': 'fr', 'Deutsch': 'de', 'magyar nyelv': 'hu', 'Italiano': 'it',
            'Polski': 'pl', 'Português': 'pt', 'limba română': 'ro', 'русский язык': 'ru', 'Español': 'es',
            'Türk dili': 'tr', 'Arabic': 'ar', 'украї́нська мо́ва': 'uk'})
        self._batch_ok = True  # False once the server shows it cannot answer arrays

    def _post(self, url: str, text, headers):
        data = {'text': text, 'source_lang': self.lang_map[self.lang_source],
                'target_lang': self.lang_map[self.lang_target]}
        r = request_with_retries(lambda: requests.post(url, json=data, headers=headers, timeout=60), what='DeepLX')
        try:
            reply = r.json()
        except ValueError:
            reply = None
        return r, reply.get('data') if isinstance(reply, dict) else None

    def _translate(self, src_list: List[str]) -> List[str]:
        url = require_param(self, 'api_url', 'DeepLX API URL')
        if self.get_param_value('auto start'):
            ensure_server(url, str(self.get_param_value('proxy') or '').strip())
        token = str(self.get_param_value('token') or '').strip()
        headers = {'Authorization': f'Bearer {token}'} if token else {}
        if self._batch_ok and len(src_list) > 1:
            r, data = self._post(url, list(src_list), headers)
            if isinstance(data, list) and len(data) == len(src_list) and all(isinstance(t, str) for t in data):
                self.wait_delay()
                return data
            self._batch_ok = False
        out = []
        for text in src_list:
            if not text.strip():
                out.append('')
                continue
            r, data = self._post(url, text, headers)
            if not isinstance(data, str):
                raise ProviderError(f'DeepLX returned an unexpected reply: {r.text[:300]}')
            out.append(data)
            self.wait_delay()
        return out
