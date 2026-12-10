"""Translators ported from BallonsTranslator: request shape and reply mapping with mocked HTTP."""
import json

import pytest

from pdftranslator.modules import build_module, get_module_params
from pdftranslator.modules.llm_chat import LLMClient


class FakeResp:
    def __init__(self, payload=None, status=200, text=None):
        self.payload = payload
        self.status_code = status
        self.text = text if text is not None else json.dumps(payload, ensure_ascii=False)

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def make(key, src='English', tgt='Tiếng Việt', **vals):
    p = get_module_params('translator', key)
    for k, v in vals.items():
        k = k.replace('__', ' ')
        if isinstance(p.get(k), dict):
            p[k]['value'] = v
        else:
            p[k] = v
    return build_module('translator', key, p, lang_source=src, lang_target=tgt)


class Recorder:
    """Stands in for requests.post/get; replies with ``reply(call)`` and records the calls."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def __call__(self, url, **kw):
        call = dict(kw, url=url)
        self.calls.append(call)
        return self.reply(call)


# -- web APIs ----------------------------------------------------------------------------------
def test_deeplx_batches_inputs(monkeypatch):
    def reply(c):
        text = c['json']['text']
        return FakeResp({'code': 200, 'data': text.upper() if isinstance(text, str) else [s.upper() for s in text]})
    rec = Recorder(reply)
    monkeypatch.setattr('requests.post', rec)
    t = make('deeplx_api', token='tk', auto__start=False)
    assert t.translate(['abc', ' ', 'xy']) == ['ABC', ' ', 'XY']
    c = rec.calls[0]
    assert len(rec.calls) == 1 and c['url'] == 'http://127.0.0.1:1188/translate'
    assert (c['json']['source_lang'], c['json']['target_lang']) == ('en', 'vi')
    assert c['headers'] == {'Authorization': 'Bearer tk'}
    rec.calls.clear()
    # over the 1500-character anonymous limit together: one request each
    assert t.translate(['x' * 1000, 'y' * 1000]) == ['X' * 1000, 'Y' * 1000]
    assert [c['json']['text'] for c in rec.calls] == ['x' * 1000, 'y' * 1000]


def test_deeplx_old_server_falls_back_to_one_request_per_item(monkeypatch):
    def reply(c):
        text = c['json']['text']
        return FakeResp({'code': 200, 'data': text[::-1] if isinstance(text, str) else 'joined'})
    rec = Recorder(reply)
    monkeypatch.setattr('requests.post', rec)
    t = make('deeplx_api', auto__start=False)
    assert t.translate(['abc', ' ', 'xy']) == ['cba', '', 'yx']
    assert len(rec.calls) == 3  # one failed batch, then the two non-blank items
    assert t.translate(['ab', 'cd']) == ['ba', 'dc'] and len(rec.calls) == 5  # no more batch tries


class FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd, self.kw, self.returncode = cmd, kw, None
        FakeProc.started.append(self)

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode


def test_deeplx_auto_start_runs_bundled_server_once(monkeypatch, tmp_path):
    from pdftranslator.modules.translators import deeplx_server as ds
    exe = tmp_path / 'deeplx.exe'
    exe.write_bytes(b'')
    listening = {'on': False}
    FakeProc.started = []

    def popen(cmd, **kw):
        listening['on'] = True  # the fake server opens its port at once
        return FakeProc(cmd, **kw)
    monkeypatch.setattr(ds, 'DEEPLX_EXE', str(exe))
    monkeypatch.setattr(ds, 'port_open', lambda host, port, timeout=0.3: listening['on'])
    monkeypatch.setattr(ds.subprocess, 'Popen', popen)
    monkeypatch.setattr(ds.os, 'name', 'nt')
    monkeypatch.setattr(ds, '_PROC', None)
    monkeypatch.setattr('requests.post', Recorder(lambda c: FakeResp({'data': ['A', 'B']})))
    t = make('deeplx_api', api_url='http://localhost:1190/translate')
    assert t.translate(['a', 'b']) == ['A', 'B']
    assert t.translate(['a', 'b']) == ['A', 'B']
    assert len(FakeProc.started) == 1
    assert FakeProc.started[0].cmd == [str(exe), '-ip', '127.0.0.1', '-port', '1190']
    ds.stop_server()
    assert FakeProc.started[0].returncode == 0


def test_deeplx_auto_start_reports_missing_server(monkeypatch, tmp_path):
    from pdftranslator.modules.translators import deeplx_server as ds
    from pdftranslator.utils import model_download

    def offline(files, **kw):
        raise OSError('offline')
    monkeypatch.setattr(ds, 'DEEPLX_EXE', str(tmp_path / 'missing.exe'))
    monkeypatch.setattr(ds, 'port_open', lambda *a, **k: False)
    monkeypatch.setattr(ds.os, 'name', 'nt')
    monkeypatch.setattr(model_download, 'ensure_files', offline)
    with pytest.raises(Exception, match='could not be downloaded'):
        make('deeplx_api').translate(['a', 'b'])
    # remote URLs are never touched
    assert ds.ensure_server('https://dlx.example.com/translate') is False


def test_papago_request(monkeypatch):
    rec = Recorder(lambda c: FakeResp({'translatedText': 'Xin chào'}))
    monkeypatch.setattr('requests.post', rec)
    assert make('papago').translate(['Hello']) == ['Xin chào']
    d = rec.calls[0]['data']
    assert (d['source'], d['target'], d['text']) == ('en', 'vi', 'Hello')


def test_yandex_browser_request_and_error(monkeypatch):
    t = make('yandex_foswly')
    rec = Recorder(lambda c: FakeResp({'code': 200, 'text': [c['params']['text'].upper()]}))
    monkeypatch.setattr(t.session, 'get', rec)
    assert t.translate(['ab', ' ', 'cd']) == ['AB', ' ', 'CD']
    assert [c['params']['lang'] for c in rec.calls] == ['en-vi', 'en-vi']
    monkeypatch.setattr(t.session, 'get', Recorder(lambda c: FakeResp({'code': 502, 'message': 'busy'})))
    with pytest.raises(Exception, match='busy'):
        t.translate(['ab'])


def test_google_keeps_line_breaks_and_escapes_html(monkeypatch):
    """The endpoint reads HTML: a newline goes as <br> (a bare one is dropped) and comes back
    as a newline; '<' / '&' in the text are escaped and restored."""
    t = make('google', delay=0)

    def reply(c):
        s = c['json'][0][0][0]
        return FakeResp([[s.replace('Cathy loves running.', 'Cathy thích chạy.').replace('<br>', '<br> ')]])
    rec = Recorder(reply)
    monkeypatch.setattr(t.session, 'post', rec)
    assert t.translate(['Cathy loves running.\nA < B & C']) == ['Cathy thích chạy.\nA < B & C']
    assert rec.calls[0]['json'][0][0][0] == 'Cathy loves running.<br>A &lt; B &amp; C'


def test_translate_blocks_keeps_blanks_and_breaks():
    """Fill-in blanks survive translation as even dotted leaders; OCR'd arrows are fixed."""
    from pdftranslator.utils.textblock import LineInfo, PdfTextBlock
    seen = []
    t = make('copy_source')
    orig = t._translate

    def spy(src):
        seen.extend(src)
        return orig(src)
    t._translate = spy
    b = PdfTextBlock([0, 0, 400, 14], source='pdf_hidden', lines=[LineInfo([0, 0, 400, 14])],
                     text=['4 We were tired, so we .... .. ......... the party early. (leave)'])
    c = PdfTextBlock([0, 20, 100, 34], source='pdf_hidden', lines=[LineInfo([0, 20, 100, 34])], text=['write --1 wrote'])
    t.keep_unchanged = False
    t.translate_blocks([b, c])
    # the dotted blank goes as a placeholder the translator keeps; the rest as it is
    assert seen == ['4 We were tired, so we _____ the party early. (leave)', 'write → wrote']
    assert b.translation == '4 We were tired, so we ................. the party early. (leave)'


def test_only_working_translators_are_registered():
    from pdftranslator.modules import valid_module_keys
    assert sorted(valid_module_keys('translator')) == [
        'baidu', 'caiyun', 'copy_source', 'deepl', 'deeplx_api', 'eztrans', 'google', 'llm', 'm2m100', 'papago',
        'sakura', 'sugoi', 'yandex', 'yandex_foswly']


def test_unsupported_language_lists_supported():
    with pytest.raises(Exception, match='Tiếng Việt'):
        make('papago', src='čeština').translate(['x'])


# -- LLM client ------------------------------------------------------------------------------
def test_llm_client_drops_response_format_without_using_the_attempt(monkeypatch):
    def reply(c):
        if 'response_format' in c['json']:
            return FakeResp({'error': 'response_format not supported'}, status=400)
        return FakeResp({'choices': [{'message': {'content': 'ok'}}]})
    rec = Recorder(reply)
    monkeypatch.setattr('requests.post', rec)
    client = LLMClient('http://x/v1', model='m', max_retries=1)
    assert client.chat([{'role': 'user', 'content': 'hi'}], json_mode=True) == 'ok'
    assert len(rec.calls) == 2


# -- LLM translator --------------------------------------------------------------------------
def llm_reply(fn):
    return lambda c: FakeResp({'choices': [{'message': {'content': fn(c)}}]})


def ids_reply(c, suffix=' (vi)'):
    user = c['json']['messages'][-1]['content']
    text = user if isinstance(user, str) else user[0]['text']
    items = json.loads(text.split('INPUT:\n', 1)[1].split('\n\nGLOSSARY:')[0].split('\n\nUse the attached')[0])
    return json.dumps({str(it['id']): it['source'] + suffix for it in items}, ensure_ascii=False)


def make_llm(**vals):
    base = dict(api_url='http://llm/v1', model='local-model', max__requests__per__minute=0, delay=0,
                retry__timeout=0)
    base.update(vals)
    return make('llm', **base)


def test_llm_request_and_ids(monkeypatch):
    rec = Recorder(llm_reply(ids_reply))
    monkeypatch.setattr('requests.post', rec)
    t = make_llm()
    assert t.translate(['Hello', 'World']) == ['Hello (vi)', 'World (vi)']
    body = rec.calls[0]['json']
    assert body['model'] == 'local-model' and body['response_format'] == {'type': 'json_object'}
    assert 'into Vietnamese' in body['messages'][0]['content']
    assert '"source": "Hello"' in body['messages'][-1]['content']


def test_llm_retries_bad_json_then_fails_cleanly(monkeypatch):
    replies = iter(['not json', '{"1": "x"}', '{"1": "A", "2": "B"}'])
    monkeypatch.setattr('requests.post', Recorder(llm_reply(lambda c: next(replies))))
    assert make_llm(retry__attempts=3).translate(['a', 'b']) == ['A', 'B']
    monkeypatch.setattr('requests.post', Recorder(llm_reply(lambda c: '{"1": "x"}')))
    with pytest.raises(Exception, match='after 2 attempt'):
        make_llm(retry__attempts=2).translate(['a', 'b'])


def test_llm_json_schema_and_glossary(monkeypatch, tmp_path):
    g = tmp_path / 'g.txt'
    g.write_text('Widget->Tiện ích #UI term\nGadget->Thiết bị\n', encoding='utf8')
    rec = Recorder(llm_reply(ids_reply))
    monkeypatch.setattr('requests.post', rec)
    make_llm(response__format='json_schema', glossary__path=str(g)).translate(['A Widget'])
    body = rec.calls[0]['json']
    assert body['response_format']['type'] == 'json_schema'
    assert list(body['response_format']['json_schema']['schema']['properties']) == ['1']
    user = body['messages'][-1]['content']
    assert 'Tiện ích' in user and 'Thiết bị' not in user  # matching mode: only terms in the text


def test_llm_history_window_and_context_recovery(monkeypatch):
    proj = object()
    rec = Recorder(llm_reply(ids_reply))
    monkeypatch.setattr('requests.post', rec)
    t = make_llm(context='history')
    t.page_context = (proj, 0)
    t.translate(['Page one'])
    t.page_context = (proj, 1)
    t.translate(['Page two'])
    roles = [m['role'] for m in rec.calls[-1]['json']['messages']]
    assert roles == ['system', 'user', 'assistant', 'user']
    assert 'Page one (vi)' in rec.calls[-1]['json']['messages'][2]['content']

    # provider says the context is too long: history is dropped without using a retry
    def reply(c):
        if len(c['json']['messages']) > 2:
            return FakeResp({'error': "This model's maximum context length is 10 tokens"}, status=400)
        return llm_reply(ids_reply)(c)
    rec2 = Recorder(reply)
    monkeypatch.setattr('requests.post', rec2)
    t.page_context = (proj, 2)
    assert t.translate(['Page three']) == ['Page three (vi)']
    assert len(rec2.calls[-1]['json']['messages']) == 2


def test_llm_vision_sends_page_image(monkeypatch):
    import numpy as np

    class Doc:
        def page_size(self, i):
            return 612, 792

        def render_page(self, i, dpi):
            return np.full((int(792 * dpi / 72), int(612 * dpi / 72), 3), 255, np.uint8)

    class Proj:
        doc = Doc()
    rec = Recorder(llm_reply(ids_reply))
    monkeypatch.setattr('requests.post', rec)
    t = make_llm(vision=True)
    t.page_context = (Proj(), 0)
    t.translate(['Hi'])
    content = rec.calls[0]['json']['messages'][-1]['content']
    assert content[1]['image_url']['url'].startswith('data:image/jpeg;base64,')
