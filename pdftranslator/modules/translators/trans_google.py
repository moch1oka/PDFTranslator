"""Google Translate (port of BT ``trans_google.py``, same public web endpoint).
Change vs BT: provider errors are raised instead of silently returning ''."""
import html
import json
import re
import time
from typing import Dict, List

import requests

from pdftranslator.utils.richtext import Html

from .base import BaseTranslator, ProviderError, register_translator  # noqa: F401 (ProviderError re-exported)

USER_AGENT_BROWSER = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
                      'Chrome/96.0.4664.110 Safari/537.36')
GOOGLE_API_KEY = 'AIzaSyATBXajvzQLTDHEQbcpq0Ihe0vWDHmO520'  # public web-widget key, as in BT
GOOGLE_API_URL = 'https://translate-pa.googleapis.com/v1/translateHtml'


@register_translator('google')
class TransGoogle(BaseTranslator):
    markup_format = 'html'
    params = {
        'delay': 0.0,
        'timeout': 15,
        'retries': 3,
        'description': 'Google Translate (web endpoint, no key).',
    }

    def _setup_translator(self):
        self.session = requests.Session()
        self.session.headers.update({'X-Goog-API-Key': GOOGLE_API_KEY, 'Content-Type': 'application/json+protobuf',
                                     'User-Agent': USER_AGENT_BROWSER})
        self.lang_map.update({'Auto': 'auto', 'English': 'en', 'Tiếng Việt': 'vi', '日本語': 'ja', '简体中文': 'zh-CN',
                              '繁體中文': 'zh-TW', '한국어': 'ko', 'Français': 'fr', 'Deutsch': 'de', 'Español': 'es',
                              'русский язык': 'ru', 'čeština': 'cs', 'Nederlands': 'nl', 'magyar nyelv': 'hu',
                              'Italiano': 'it', 'Polski': 'pl', 'Português': 'pt-PT', 'Brazilian Portuguese': 'pt',
                              'limba română': 'ro', 'Türk dili': 'tr', 'украї́нська мо́ва': 'uk', 'Thai': 'th',
                              'Arabic': 'ar', 'Hindi': 'hi', 'Malayalam': 'ml', 'Tamil': 'ta'})

    def _post(self, payload):
        """POST with retries: the web endpoint answers bursts (a dense page = 100+ requests)
        with transient 502/503/429, which pass on a retry a few seconds later."""
        retries = max(0, int(self.get_param_value('retries')))
        for attempt in range(retries + 1):
            last = attempt == retries
            try:
                r = self.session.post(GOOGLE_API_URL, json=payload, timeout=float(self.get_param_value('timeout')))
            except requests.RequestException as e:
                if last:
                    raise ProviderError(f'Google Translate request failed: {e}')
            else:
                if r.status_code < 400:
                    return r
                if last or not (r.status_code == 429 or r.status_code >= 500):
                    raise ProviderError(f'Google Translate HTTP {r.status_code}: {r.text[:200]}')
            time.sleep(min(30.0, 2.0 * 3 ** attempt))  # 2, 6, 18 s

    def _one(self, text: str, src: str, tgt: str) -> str:
        # the endpoint takes HTML: a plain newline is lost, <br> comes back. Styled text
        # (richtext.Html) is sent as is and its HTML reply returned as is.
        is_html = isinstance(text, Html)
        body = str(text) if is_html else html.escape(text, quote=False).replace('\n', '<br>')
        payload = [[[body], src, tgt], 'wt_lib']
        r = self._post(payload)
        try:
            data = r.json()
        except json.JSONDecodeError:
            raise ProviderError('Google Translate returned non-JSON')
        out = None
        if isinstance(data, list) and data and isinstance(data[0], list) and data[0]:
            first = data[0][0]
            out = first if isinstance(first, str) else (first[0] if isinstance(first, list) and first else None)
        if out is None:
            raise ProviderError(f'Unexpected Google Translate reply: {str(data)[:200]}')
        if is_html:
            return re.sub(r'\s*<br\s*/?>\s*', '<br>', out)
        return html.unescape(re.sub(r'\s*<br\s*/?>\s*', '\n', out))

    def _translate(self, src_list: List[str]) -> List[str]:
        src = self.lang_map.get(self.lang_source, 'auto')
        tgt = self.lang_map.get(self.lang_target, 'vi')
        delay = float(self.get_param_value('delay'))
        res = []
        for t in src_list:
            if not t.strip():
                res.append('')
                continue
            res.append(self._one(t, src, tgt))
            if delay > 0:
                time.sleep(delay)
        return res
