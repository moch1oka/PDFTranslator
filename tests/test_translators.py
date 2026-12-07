"""Translator helpers that need no network."""
import os.path as osp
import sys

import pytest

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from pdftranslator.modules.translators import trans_google  # noqa: E402
from pdftranslator.modules.translators.trans_google import ProviderError, TransGoogle  # noqa: E402


class _Resp:
    def __init__(self, code, data=None):
        self.status_code, self._data, self.text = code, data, '<html>Error %d</html>' % code

    def json(self):
        return self._data


def _google(monkeypatch, replies):
    t = TransGoogle()
    calls = []

    def post(*a, **k):
        calls.append(1)
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(t.session, 'post', post)
    monkeypatch.setattr(trans_google.time, 'sleep', lambda s: None)
    return t, calls


def test_google_retries_transient_errors(monkeypatch):
    """A dense page sends 100+ requests; Google answers bursts with 502/429 that pass on retry."""
    import requests
    t, calls = _google(monkeypatch, [_Resp(502), requests.ConnectionError('reset'), _Resp(429),
                                     _Resp(200, [['Xin chào']])])
    assert t._one('Hello', 'en', 'vi') == 'Xin chào'
    assert len(calls) == 4


def test_unchanged_translation_keeps_original(monkeypatch):
    """'W.A. MOZART' -> 'WAMOZART': redrawing a name only loses its look; copy_source still re-renders."""
    from pdftranslator.modules.translators.trans_copy import TransCopySource
    from pdftranslator.utils.textblock import PdfTextBlock
    t, _ = _google(monkeypatch, [_Resp(200, [['WAMOZART', 'Xin chào']])])
    a = PdfTextBlock([0, 0, 50, 10], source='image', text=['W.A. MOZART'])
    b = PdfTextBlock([0, 20, 50, 30], source='image', text=['Hello'])
    monkeypatch.setattr(t, '_translate', lambda src: ['WAMOZART', 'Xin ​​chào'])
    t.translate_blocks([a, b])
    assert (a.translation, a.keep_original) == ('', 'same')
    assert (b.translation, b.keep_original) == ('Xin chào', '')
    c = PdfTextBlock([0, 0, 50, 10], source='image', text=['W.A. MOZART'])
    TransCopySource().translate_blocks([c])
    assert c.translation == 'W.A. MOZART' and not c.keep_original


def test_google_gives_up_and_does_not_retry_client_errors(monkeypatch):
    t, calls = _google(monkeypatch, [_Resp(502)] * 4)
    with pytest.raises(ProviderError, match='HTTP 502'):
        t._one('Hello', 'en', 'vi')
    assert len(calls) == 4  # 1 + 3 retries
    t, calls = _google(monkeypatch, [_Resp(400)])
    with pytest.raises(ProviderError, match='HTTP 400'):
        t._one('Hello', 'en', 'vi')
    assert len(calls) == 1
