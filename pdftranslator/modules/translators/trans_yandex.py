"""Yandex Cloud Translate API (port of BT ``trans_yandex.py``). A key starting with
``trnsl.`` uses the old v1.5 API."""
from typing import List

import requests

from .base import BaseTranslator, ProviderError, register_translator, request_with_retries, require_param

API_V15 = 'https://translate.yandex.net/api/v1.5/tr.json/translate'
API_CLOUD = 'https://translate.api.cloud.yandex.net/translate/v2/translate'


@register_translator('yandex')
class YandexTranslator(BaseTranslator):
    params = {
        'api_key': {'type': 'secret', 'value': '', 'display_name': 'API Key'},
        'folder_id': {'type': 'editor', 'value': '', 'display_name': 'Folder ID (user accounts)'},
        'delay': 0.0,
        'description': 'Yandex Cloud Translate (API key).',
    }

    def _setup_translator(self):
        self.lang_map.update({
            '简体中文': 'zh', '日本語': 'ja', 'English': 'en', '한국어': 'ko', 'Tiếng Việt': 'vi', 'čeština': 'cs',
            'Nederlands': 'nl', 'Français': 'fr', 'Deutsch': 'de', 'magyar nyelv': 'hu', 'Italiano': 'it',
            'Polski': 'pl', 'Português': 'pt', 'limba română': 'ro', 'русский язык': 'ru', 'Español': 'es',
            'Türk dili': 'tr', 'Arabic': 'ar', 'Malayalam': 'ml', 'Tamil': 'ta', 'Hindi': 'hi'})

    def _translate(self, src_list: List[str]) -> List[str]:
        key = require_param(self, 'api_key', 'Yandex API key')
        tgt = self.lang_map[self.lang_target]
        if key.startswith('trnsl.'):
            out = []
            for text in src_list:
                r = request_with_retries(lambda: requests.get(API_V15, params={'key': key, 'text': text, 'lang': tgt,
                                                                               'format': 'plain'}, timeout=30),
                                         what='Yandex')
                out.append((r.json().get('text') or [''])[0])
                self.wait_delay()
            return out
        body = {'targetLanguageCode': tgt, 'sourceLanguageCode': self.lang_map[self.lang_source], 'texts': src_list}
        if self.get_param_value('folder_id'):
            body['folderId'] = self.get_param_value('folder_id')
        r = request_with_retries(lambda: requests.post(API_CLOUD, json=body, headers={'Authorization': f'Api-Key {key}'},
                                                       timeout=30), what='Yandex')
        tr = r.json().get('translations') or []
        if len(tr) != len(src_list):
            raise ProviderError(f'Yandex returned an unexpected reply: {r.text[:300]}')
        return [t.get('text', '') for t in tr]
