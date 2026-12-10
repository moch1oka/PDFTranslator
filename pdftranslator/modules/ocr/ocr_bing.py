"""Bing Visual Search OCR (the web endpoint bing.com/images uses), after moch1oka/ocr-sub-cloud
``bing.py``: upload the image, get an insights token from the redirect, ask the knowledge API
for the OCR skill. No key; every crop goes to Microsoft.

Bing answers empty to plain ``requests`` clients, so the session is curl_cffi impersonating
Chrome over HTTP/1.1 (auto-installed)."""
from __future__ import annotations

import base64
import io
import json
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from ..exceptions import ModuleRunError
from .base import OCRBase, join_rows, quad_box, register_OCR
from .cloud_common import SessionPool, Spacing, cloud_lang, post_with_retry


def _encode(img: np.ndarray, min_dim: int = 50, max_dim: int = 3000, max_pixels: int = 3_000_000,
            max_bytes: int = 750_000):
    """PNG (JPEG when too big) of ``img`` within Bing's limits: sides >= 50 px (smaller crops
    get HTTP 400), <= 3000 px and 3 MP.

    >>> raw, w, h = _encode(np.zeros((20, 300, 3), np.uint8)); (w, h, raw[:4])
    (750, 50, b'\\x89PNG')
    """
    im = Image.fromarray(img).convert('RGB')
    w, h = im.size
    scale = max(1.0, min_dim / w, min_dim / h)
    scale = min(scale, max_dim / w, max_dim / h, (max_pixels / (w * h)) ** 0.5)
    if scale != 1.0:
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    if buf.tell() > max_bytes:
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=90)
    return buf.getvalue(), im.size[0], im.size[1]


def _insights_token(location: str) -> str:
    """insightsToken of the upload redirect (any letter case), as sent.

    >>> _insights_token('/images/search?view=detailV2&insightsToken=ccid_a%2Fb&FORM=x')
    'ccid_a%2Fb'
    """
    for part in urlparse(location).query.split('&'):
        k, _, v = part.partition('=')
        if k.lower() == 'insightstoken':
            return v
    return ''


def _box(line: dict):
    q = line.get('boundingBox') or {}
    try:
        return quad_box([(q[k]['x'], q[k]['y']) for k in ('topLeft', 'topRight', 'bottomRight', 'bottomLeft')])
    except (KeyError, TypeError):
        return None


def _lines(data: dict) -> str:
    """Text of a knowledge answer, one row per line (see ``join_rows``).

    >>> def L(t, x, y, h=10): return {'text': t, 'boundingBox': {'topLeft': {'x': x, 'y': y},
    ...     'topRight': {'x': x + 5, 'y': y}, 'bottomRight': {'x': x + 5, 'y': y + h}, 'bottomLeft': {'x': x, 'y': y + h}}}
    >>> d = {'tags': [{'displayName': '##TextRecognition', 'actions': [{'_type': 'ImageKnowledge/TextRecognitionAction',
    ...     'data': {'regions': [{'lines': [L('title', 40, 1), L(' 3.6. ', 0, 0), L('next', 0, 14)]}]}}]}]}
    >>> _lines(d)
    '3.6. title\\nnext'
    >>> _lines({'tags': [{'displayName': ''}]})
    ''
    """
    tag = next((t for t in data.get('tags', []) if t.get('displayName') == '##TextRecognition'), None)
    items = []
    for a in (tag or {}).get('actions', []):
        if a.get('_type') == 'ImageKnowledge/TextRecognitionAction':
            for r in a.get('data', {}).get('regions', []):
                items.extend((l.get('text', ''), _box(l)) for l in r.get('lines', []))
    return join_rows(items)


@register_OCR('bing_ocr')
class OCRBing(OCRBase):
    dependencies = ['curl_cffi']
    params = {
        'threads': {
            'value': 16,
            'description': 'Lines sent to Bing at once. More is faster but more likely to be refused.',
            'display_name': 'Parallel requests',
        },
        'min_interval': {
            'value': 0.0,
            'description': 'Seconds between the starts of two requests (0 = none).',
            'display_name': 'Min. interval (s)',
        },
        'language': {
            'value': 'auto',
            'description': "Language hint: auto = the project's source language (Translator settings), or a code such as ja, en, vi.",
            'display_name': 'Language',
        },
        'description': 'Bing Visual Search OCR (free web endpoint, no key; images are sent to Microsoft)',
    }

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self._spacing = Spacing()
        self._sessions = SessionPool(self._new_session)

    @staticmethod
    def _new_session():
        from curl_cffi import CurlHttpVersion, requests
        return requests.Session(impersonate='chrome', http_version=CurlHttpVersion.V1_1)

    def parallel_requests(self) -> int:
        try:
            return max(1, int(self.get_param_value('threads')))
        except (TypeError, ValueError):
            return 1

    def _interval(self) -> float:
        try:
            return max(0.0, float(self.get_param_value('min_interval')))
        except (TypeError, ValueError):
            return 0.0

    def ocr_img(self, img: np.ndarray) -> str:
        from curl_cffi import CurlMime
        if img is None or img.size == 0:
            return ''
        raw, _, _ = _encode(img)
        lang = cloud_lang(self.get_param_value('language'))
        q = f'setlang={lang.bing_setlang}&mkt={lang.bing_mkt}'
        sess = self._sessions.get()
        self._spacing.wait(self._interval())

        upload = f'https://www.bing.com/images/search?view=detailv2&iss=sbiupload&{q}'
        host = 'www.bing.com'
        for _ in range(2):  # owocr / LunaTranslator: a regional host may answer with its own upload URL
            mp = CurlMime()
            try:
                mp.addpart(name='imgurl', data='')
                mp.addpart(name='cbir', data='sbi')
                mp.addpart(name='imageBin', data=base64.b64encode(raw).decode('ascii'))
                r1 = post_with_retry(sess, upload, 'bing_ocr (upload)', ok=(302,), stop=self.stop_requested,
                                     multipart=mp, allow_redirects=False, timeout=20)
            finally:
                mp.close()
            loc = r1.headers.get('Location', '')
            if loc.startswith('https://'):
                host = urlparse(loc).netloc or host
            if not loc.startswith('https://') or _insights_token(loc):
                break
            upload = loc
        token = _insights_token(loc)
        if not token:  # a consent / verification page instead of the result
            raise ModuleRunError(f'bing_ocr: the upload gave no image token (redirected to {host}{urlparse(loc).path})')

        req = {'imageInfo': {'imageInsightsToken': token, 'source': 'Url'},
               'knowledgeRequest': {'invokedSkills': ['OCR'], 'index': 1}}
        mp = CurlMime()
        try:
            mp.addpart(name='knowledgeRequest', content_type='application/json', data=json.dumps(req))
            r2 = post_with_retry(sess, f'https://{host}/images/api/custom/knowledge?{q}', 'bing_ocr',
                                 stop=self.stop_requested, multipart=mp, timeout=20,
                                 headers={'origin': 'https://www.bing.com',
                                          'referer': f'https://www.bing.com/images/search?view=detailV2&insightstoken={token}'})
        finally:
            mp.close()
        try:
            data = r2.json()
        except Exception as e:
            raise ModuleRunError('bing_ocr: the answer was not JSON') from e
        return _lines(data)
