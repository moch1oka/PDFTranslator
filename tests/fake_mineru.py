"""Fake MinerU server for tests: local (sync + async, optional /v1 prefix) and cloud v4.

The middle.json it returns is built from the uploaded PDF with PyMuPDF (text blocks ->
``text`` paragraphs, images -> ``image`` groups); pages without any text get a scanned
paragraph from ``SCAN_TEXT`` so the "MinerU OCR text" path is exercised.
"""
from __future__ import annotations

import io
import json
import re
import threading
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pymupdf as fitz

# t1_hardsub_plain: drawn text position (pt) and content
SCAN_TEXT = {'bbox': [79, 110, 552, 191], 'lines': [([79, 110, 230, 134], 'Chapter One'),
                                                    ([79, 145, 400, 169], 'A storm was coming'),
                                                    ([79, 168, 552, 191], 'over the quiet town.')]}

# t9_rotated: what MinerU 4.3 really returns for the signs drawn in the embedded images
# (text upright in unrotated space, shown sideways on the /Rotate pages): right boxes,
# text read sideways. (page-text marker, unrotated bbox, MinerU text)
SIDEWAYS_SIGNS = [('Rotated page heading', [89, 376, 333, 417], 'Sign on the wall'),
                  ('Text under the picture.', [90, 175, 321, 217], 'Sse Ssod ogn')]


def build_middle(pdf_bytes: bytes) -> dict:
    doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    info = []
    for i, page in enumerate(doc):
        paras = []
        d = page.get_text('dict')
        for b in d['blocks']:
            if b['type'] == 0:
                lines = [{'bbox': l['bbox'], 'spans': [{'type': 'text', 'content': s['text'], 'bbox': s['bbox']}
                                                         for s in l['spans']]} for l in b['lines']]
                paras.append({'type': 'text', 'bbox': list(b['bbox']), 'lines': lines})
        for im in page.get_image_info():
            bb = list(im['bbox'])
            paras.append({'type': 'image', 'bbox': bb, 'blocks': [{'type': 'image_body', 'bbox': bb}]})
        if not page.get_text().strip() and page.get_images():
            paras.append({'type': 'text', 'bbox': SCAN_TEXT['bbox'], 'lines': [
                {'bbox': bb, 'spans': [{'type': 'text', 'content': t}]} for bb, t in SCAN_TEXT['lines']]})
        info.append({'page_idx': i, 'page_size': [page.rect.width, page.rect.height], 'para_blocks': paras})
    return {'pdf_info': info, '_backend': 'fake', '_version_name': 'fake-1'}


def build_docvortex(pdf_bytes: bytes) -> dict:
    """MinerU >= 4 ``middle_json.json``: normalised boxes in the *displayed* page, one text
    per block, no line boxes (like the real server)."""
    doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    pages, sizes = [], []
    for i, page in enumerate(doc):
        W, H = page.rect.width, page.rect.height          # displayed size
        m = page.rotation_matrix                            # unrotated -> displayed

        def nb(b):
            r = (fitz.Rect(b) * m).normalize()
            return [round(r.x0 / W, 3), round(r.y0 / H, 3), round(r.x1 / W, 3), round(r.y1 / H, 3)]
        blocks = []
        for b in page.get_text('dict')['blocks']:
            if b['type'] == 0:
                txt = ' '.join(''.join(s['text'] for s in l['spans']).strip() for l in b['lines'])
                blocks.append({'type': 'text', 'index': len(blocks), 'bbox': nb(b['bbox']),
                               'content': [{'type': 'text', 'content': txt.replace(' ', ' ')}]})
        for im in page.get_image_info():
            bb = nb(im['bbox'])
            blocks.append({'type': 'image', 'index': len(blocks), 'bbox': bb, 'content': [
                {'type': 'image_body', 'index': len(blocks), 'bbox': bb, 'content': '', 'image_path': 'images/x.jpg'}]})
        for marker, bb, txt in SIDEWAYS_SIGNS:
            if marker in page.get_text():
                blocks.append({'type': 'text', 'index': len(blocks), 'bbox': nb(bb),
                               'content': [{'type': 'text', 'content': txt}]})
        if not page.get_text().strip() and page.get_images():
            blocks.append({'type': 'text', 'index': len(blocks), 'bbox': nb(SCAN_TEXT['bbox']),
                           'content': [{'type': 'text', 'content': ' '.join(t for _, t in SCAN_TEXT['lines'])}]})
        pages.append({'page_idx': i, 'blocks': blocks})
        sizes.append({'page_idx': i, 'width_pt': W, 'height_pt': H})
    return {'metadata': {'producer': {'name': 'mineru', 'version': '4.3.0'}},
            'extensions': {'mineru': {'tier': 'basic'}, 'docvortex_layout': {'version': 1, 'pages': sizes}},
            'pages': pages, 'schema': 'docvortex.middle', 'schema_version': '2.0'}


def v1_zip(pdf: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('markdown.md', '# fake')
        z.writestr('middle_json.json', json.dumps(build_docvortex(pdf)))
        z.writestr('structured_content.json', '{}')
    return buf.getvalue()


def _pdf_from_multipart(body: bytes) -> bytes:
    a = body.find(b'%PDF')
    b = body.rfind(b'%%EOF')
    return body[a:b + 5] if a >= 0 and b > a else b''


class FakeMinerU:
    """``mode``: 'legacy' (MinerU <= 3 routes, optional ``prefix``), 'v1' (mineru-api >= 4
    ``/v1/tasks``) or 'file_parse' (``/v1/file_parse`` gateway; ``fp_sync`` answers 200 zip)."""

    def __init__(self, prefix: str = '', token: str = '', async_polls: int = 2, mode: str = 'legacy',
                 fp_sync: bool = False):
        self.prefix, self.token, self.async_polls = prefix, token, async_polls
        self.mode, self.fp_sync = mode, fp_sync
        self.tasks, self.batches, self.calls = {}, {}, []
        self.v1_tasks, self.v1_files, self.fp = {}, {}, {}
        self.headers_seen = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj=None, raw=None, ctype='application/json'):
                data = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                n = int(self.headers.get('Content-Length') or 0)
                return self.rfile.read(n) if n else b''

            def _auth_ok(self):
                return not outer.token or self.headers.get('Authorization') == f'Bearer {outer.token}'

            def _local(self, path):
                p = outer.prefix
                return path[len(p):] if p and path.startswith(p) else (path if not p else None)

            # ---- MinerU >= 4 -------------------------------------------------------
            def _v1_get(self, path):
                if not self._auth_ok():
                    return self._send(401, {'error': {'code': 'unauthorized'}})
                if path == '/v1/health' and outer.mode == 'v1':
                    return self._send(200, {'status': 'ok', 'version': '4.3.0', 'runtime': {'device': 'cpu'}})
                m = re.match(r'^/v1/tasks/(\w+)$', path)
                if m and outer.mode == 'v1':
                    t = outer.v1_tasks.get(m.group(1))
                    if t is None:
                        return self._send(404, {'error': {'code': 'task_not_found'}})
                    f = outer.v1_files[t['fid']]
                    if f['pdf'] is not None:
                        t['polls'] += 1
                    st = 'completed' if t['polls'] >= outer.async_polls else ('running' if f['pdf'] else 'waiting-file')
                    fe = {'file_id': t['fid'], 'file_name': f['name'], 'status': st}
                    if st == 'completed':
                        fe['result_url'] = f'/v1/files/{t["fid"]}/content'   # relative on purpose
                    return self._send(200, {'task_id': m.group(1), 'status': st, 'files': [fe]})
                m = re.match(r'^/v1/files/([\w-]+)/content$', path)
                if m and outer.mode == 'v1':
                    return self._send(200, raw=v1_zip(outer.v1_files[m.group(1)]['pdf']), ctype='application/zip')
                m = re.match(r'^/v1/file_parse/(\w+)(/result)?$', path)
                if m and outer.mode == 'file_parse':
                    r = outer.fp.get(m.group(1))
                    if r is None:
                        return self._send(404, {'error': {'code': 'request_not_found', 'message': 'Unknown'}})
                    if m.group(2):
                        return self._send(200, raw=v1_zip(r['pdf']), ctype='application/zip')
                    r['polls'] += 1
                    st = 'completed' if r['polls'] >= outer.async_polls else 'running'
                    return self._send(200, dict(self._fp_payload(m.group(1)), status=st))
                return None

            def _fp_payload(self, rid):
                return {'request_id': rid, 'task_id': 'job_' + rid, 'status': 'running',
                        'status_url': f'http://127.0.0.1:{outer.port}/v1/file_parse/{rid}',
                        'result_url': f'/v1/file_parse/{rid}/result', 'output_formats': ['default'], 'error': None}

            def _v1_post(self, path, body):
                if not path.startswith('/v1/') or outer.mode == 'legacy':
                    return None
                if not self._auth_ok():
                    return self._send(401, {'error': {'code': 'unauthorized'}})
                if path == '/v1/tasks' and outer.mode == 'v1':
                    req = json.loads(body)
                    f0 = req['files'][0]
                    if not f0.get('bytes') or not f0.get('file_name'):
                        return self._send(400, {'error': {'code': 'invalid_request'}})
                    tid, fid = 'job_' + uuid.uuid4().hex[:8], 'file-' + uuid.uuid4().hex[:8]
                    outer.v1_tasks[tid] = {'fid': fid, 'polls': 0, 'req': req}
                    outer.v1_files[fid] = {'name': f0['file_name'], 'pdf': None, 'bytes': f0['bytes']}
                    up = {'url': f'http://127.0.0.1:{outer.port}/v1/tasks/{tid}/uploads/{fid}',
                          'headers': {'Content-Type': 'application/octet-stream'}, 'expires_at': 0}
                    return self._send(202, {'task_id': tid, 'status': 'waiting-file', 'files': [
                        {'file_id': fid, 'file_name': f0['file_name'], 'status': 'waiting-file', 'upload': up}]})
                if path == '/v1/file_parse' and outer.mode == 'file_parse':
                    pdf = _pdf_from_multipart(body)
                    mm = re.search(rb'name="request_id"\r\n\r\n(\w+)', body)
                    rid = mm.group(1).decode() if mm else uuid.uuid4().hex
                    outer.fp[rid] = {'pdf': pdf, 'polls': 0, 'body': body}
                    if outer.fp_sync:
                        return self._send(200, raw=v1_zip(pdf), ctype='application/zip')
                    return self._send(202, self._fp_payload(rid))
                return self._send(404, {'detail': 'Not Found'})

            def do_GET(self):
                outer.calls.append(('GET', self.path))
                outer.headers_seen.append(dict(self.headers))
                path = self.path
                if outer.mode != 'legacy':
                    r = self._v1_get(path)
                    if r is not None or path.startswith('/v1/'):
                        return r if r is not None else self._send(404, {'detail': 'Not Found'})
                m = re.match(r'^/api/v4/extract-results/batch/([\w-]+)$', path)
                if m:
                    if not self._auth_ok():
                        return self._send(401, {'msg': 'unauthorized'})
                    b = outer.batches.get(m.group(1))
                    if b is None:
                        return self._send(200, {'code': 0, 'data': {'extract_result': []}})
                    b['polls'] += 1
                    state = 'done' if b['polls'] > 1 and b.get('pdf') else 'running'
                    row = {'file_name': b['name'], 'state': state}
                    if state == 'done':
                        row['full_zip_url'] = f'http://127.0.0.1:{outer.port}/zip/{m.group(1)}'
                    return self._send(200, {'code': 0, 'data': {'batch_id': m.group(1), 'extract_result': [row]}})
                m = re.match(r'^/zip/([\w-]+)$', path)
                if m:
                    buf = io.BytesIO()
                    with zipfile.ZipFile(buf, 'w') as z:
                        z.writestr('full.md', '# fake')
                        z.writestr('layout.json', json.dumps(build_middle(outer.batches[m.group(1)]['pdf'])))
                    return self._send(200, raw=buf.getvalue(), ctype='application/zip')
                lp = self._local(path)
                if lp is None:
                    return self._send(404, {'detail': 'Not Found'})
                if lp == '/health':
                    return self._send(200, {'status': 'healthy', 'protocol_version': 1})
                m = re.match(r'^/tasks/([\w-]+)(/result)?$', lp)
                if m:
                    t = outer.tasks.get(m.group(1))
                    if t is None:
                        return self._send(404, {'detail': 'task not found'})
                    if m.group(2):
                        return self._send(200, {'results': {t['name']: {'middle_json': json.dumps(t['middle'])}}})
                    t['polls'] += 1
                    return self._send(200, {'task_id': m.group(1),
                                            'status': 'completed' if t['polls'] >= outer.async_polls else 'processing'})
                return self._send(404, {'detail': 'Not Found'})

            def do_POST(self):
                outer.calls.append(('POST', self.path))
                outer.headers_seen.append(dict(self.headers))
                body = self._body()
                if outer.mode != 'legacy':
                    r = self._v1_post(self.path, body)
                    if r is not None or self.path.startswith('/v1/'):
                        return r
                if self.path == '/api/v4/file-urls/batch':
                    if not self._auth_ok():
                        return self._send(401, {'msg': 'unauthorized'})
                    req = json.loads(body)
                    bid = uuid.uuid4().hex[:12]
                    outer.batches[bid] = {'name': req['files'][0]['name'], 'polls': 0, 'pdf': None}
                    return self._send(200, {'code': 0, 'data': {
                        'batch_id': bid, 'file_urls': [f'http://127.0.0.1:{outer.port}/upload/{bid}']}})
                lp = self._local(self.path)
                if lp not in ('/file_parse', '/tasks'):
                    return self._send(404, {'detail': 'Not Found'})
                if not self._auth_ok():
                    return self._send(401, {'detail': 'unauthorized'})
                if b'return_middle_json' not in body:
                    return self._send(422, {'detail': 'missing return_middle_json'})
                pdf = _pdf_from_multipart(body)
                mm = re.search(rb'filename="([^"]+)"', body)
                name = mm.group(1).decode() if mm else 'file.pdf'
                stem = name.rsplit('.', 1)[0]
                middle = build_middle(pdf)
                if lp == '/file_parse':
                    return self._send(200, {'backend': 'fake', 'results': {stem: {'middle_json': json.dumps(middle)}}})
                tid = uuid.uuid4().hex[:10]
                outer.tasks[tid] = {'name': stem, 'middle': middle, 'polls': 0}
                return self._send(202, {'task_id': tid, 'status': 'pending'})

            def do_PUT(self):
                outer.calls.append(('PUT', self.path))
                outer.headers_seen.append(dict(self.headers))
                body = self._body()
                m = re.match(r'^/v1/tasks/(\w+)/uploads/([\w-]+)$', self.path)
                if m and outer.mode == 'v1':
                    if self.headers.get('Content-Type') != 'application/octet-stream' or not self._auth_ok():
                        return self._send(400, {'error': {'code': 'bad_upload'}})
                    f = outer.v1_files[m.group(2)]
                    if len(body) != f['bytes']:
                        return self._send(400, {'error': {'code': 'size_mismatch'}})
                    f['pdf'] = body
                    return self._send(200, {'task_id': m.group(1), 'file_id': m.group(2), 'status': 'pending'})
                m = re.match(r'^/upload/([\w-]+)$', self.path)
                if not m or self.headers.get('Content-Type') or self.headers.get('Authorization'):
                    return self._send(403, {'msg': 'signature mismatch'})
                outer.batches[m.group(1)]['pdf'] = body
                return self._send(200, {})

        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.port = self.httpd.server_address[1]
        self.url = f'http://127.0.0.1:{self.port}'
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()
