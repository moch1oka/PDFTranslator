"""Baidu translate API (port of BT ``trans_baidu.py``): appId + secret key from
fanyi-api.baidu.com; lines joined with newlines in one signed request."""
import hashlib
import random
from typing import List

import requests

from .base import BaseTranslator, ProviderError, register_translator, request_with_retries, require_param


@register_translator('baidu')
class BaiduTranslator(BaseTranslator):
    params = {
        'appId': {'type': 'editor', 'value': '', 'display_name': 'App ID'},
        'token': {'type': 'secret', 'value': '', 'display_name': 'Secret key'},
        'delay': 0.0,
        'description': 'Baidu translate API (needs an App ID and secret key).',
    }

    def _setup_translator(self):
        self.lang_map.update({'简体中文': 'zh', '繁體中文': 'cht', '日本語': 'jp', 'English': 'en', '한국어': 'kor',
                              'Tiếng Việt': 'vie', 'Français': 'fra', 'Deutsch': 'de', 'Español': 'spa',
                              'русский язык': 'ru', 'Italiano': 'it', 'Português': 'pt', 'Thai': 'th', 'Arabic': 'ara'})

    def _translate(self, src_list: List[str]) -> List[str]:
        app_id = require_param(self, 'appId', 'Baidu App ID')
        key = require_param(self, 'token', 'Baidu secret key')
        sizes, lines = [], []
        for q in src_list:
            parts = q.split('\n')
            sizes.append(len(parts))
            lines.extend(parts)
        query = '\n'.join(lines)
        salt = str(random.randint(32768, 65536))
        sign = hashlib.md5((app_id + query + salt + key).encode('utf-8')).hexdigest()
        data = {'appid': app_id, 'q': query, 'from': self.lang_map[self.lang_source],
                'to': self.lang_map[self.lang_target], 'salt': salt, 'sign': sign}
        r = request_with_retries(lambda: requests.post('https://fanyi-api.baidu.com/api/trans/vip/translate', data=data,
                                                       timeout=30), what='Baidu')
        res = r.json()
        if 'trans_result' not in res:
            raise ProviderError(f'Baidu returned {res} (are the App ID / key right?)')
        out_lines = [v for ret in res['trans_result'] for v in ret['dst'].split('\n')]
        out, i = [], 0
        for n in sizes:
            out.append('\n'.join(out_lines[i:i + n]))
            i += n
        return out
