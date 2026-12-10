"""Caiyun (彩云小译) API (port of BT ``trans_caiyun.py``)."""
from typing import List

import requests

from .base import BaseTranslator, ProviderError, register_translator, request_with_retries, require_param


@register_translator('caiyun')
class CaiyunTranslator(BaseTranslator):
    params = {
        'token': {'type': 'secret', 'value': '', 'display_name': 'Token'},
        'delay': 0.0,
        'description': 'Caiyun translate API (zh / ja / en; needs a token).',
    }

    def _setup_translator(self):
        self.lang_map.update({'简体中文': 'zh', '繁體中文': 'zh', '日本語': 'ja', 'English': 'en'})

    def _translate(self, src_list: List[str]) -> List[str]:
        token = require_param(self, 'token', 'Caiyun token')
        body = {'source': src_list, 'trans_type': self.lang_map[self.lang_source] + '2' + self.lang_map[self.lang_target],
                'request_id': 'pdftranslator', 'detect': True}
        r = request_with_retries(lambda: requests.post('http://api.interpreter.caiyunai.com/v1/translator', json=body,
                                                       headers={'x-authorization': 'token ' + token}, timeout=30),
                                 what='Caiyun')
        out = r.json().get('target')
        if not isinstance(out, list) or len(out) != len(src_list):
            raise ProviderError(f'Caiyun returned an unexpected reply: {r.text[:300]}')
        return [str(t) for t in out]
