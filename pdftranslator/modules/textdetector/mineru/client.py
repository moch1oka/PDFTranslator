"""MinerU clients: one interface, one adapter per endpoint type (spec 2.1).

``parse(pdf_path, stop_event) -> middle`` returns MinerU's middle JSON as a dict for the whole
file. Two schemas exist and both are accepted by ``layout.parse_middle``:
- MinerU <= 3.x ``middle.json``: ``{"pdf_info": [{"page_idx", "page_size", "para_blocks"}]}``;
- MinerU >= 4.x ``middle_json.json`` (``"schema": "docvortex.middle"``):
  ``{"pages": [{"page_idx", "blocks": [{"type", "bbox" (0-1), "content"}]}],
  "extensions": {"docvortex_layout": {"pages": [{"page_idx", "width_pt", "height_pt"}]}}}``.

Protocols (checked against the mineru 4.3.0 sources and docs, 2026-12):
- ``auto``        : asks ``GET {api}/v1/health``; a MinerU >= 4 server -> ``local_v1``, otherwise
  the legacy ``local_sync``.
- ``local_v1``    : ``mineru-api`` >= 4. ``POST /v1/tasks`` JSON ``{"files": [{"file_name", "bytes",
  "sha256sum"}], "tier", "ocr_mode", "output_formats": ["default"]}`` -> 202 with
  ``files[].upload {url, headers}``; ``PUT`` the bytes there with those headers; poll
  ``GET /v1/tasks/{id}`` (``completed|partial|failed|canceled``); download
  ``files[].result_url`` (zip with ``middle_json.json``).
- ``file_parse_v1``: ``mineru-file-parse`` gateway (port 8003). ``POST /v1/file_parse`` multipart
  ``file`` + ``tier``/``ocr_mode``/``output_formats``/``wait_timeout`` -> 200 zip, or 202 JSON
  with ``status_url``/``result_url`` to poll.
- ``local_sync``  : MinerU <= 3.x ``POST {api}/file_parse`` multipart ``files=@x.pdf`` +
  ``return_middle_json``; reply ``{"results": {"<name>": {"middle_json": <str|dict>}}}``.
- ``local_async`` : MinerU <= 3.x ``POST {api}/tasks`` -> ``{"task_id"}``; poll ``GET /tasks/{id}``;
  ``GET /tasks/{id}/result``. Finished tasks expire (404).
- ``cloud_v4``    : ``https://mineru.net/api/v4``, ``Authorization: Bearer <token>``;
  ``POST /file-urls/batch`` -> ``{"data": {"batch_id", "file_urls"}}``; ``PUT`` the file to
  the presigned URL (no Content-Type header); poll ``GET /extract-results/batch/{id}`` until
  ``extract_result[].state == "done"``; download ``full_zip_url``; read ``layout.json``
  (= middle.json) or ``*_middle.json``. Limits: 200 MB and 600 pages per file — larger
  files are split into page chunks here.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import os.path as osp
import time
import uuid
import zipfile
from typing import Callable, Dict, List, Optional, Tuple

import pymupdf as fitz
import requests

from pdftranslator.modules.exceptions import ModuleRunError
from pdftranslator.utils.logger import logger as LOGGER

ENDPOINT_TYPES = ('auto', 'local_v1', 'file_parse_v1', 'local_sync', 'local_async', 'cloud_v4')
OCR_MODES = ('auto', 'txt', 'ocr')
V1_TIERS = ('', 'flash', 'basic', 'standard', 'advanced')
CLOUD_MAX_PAGES = 600
CLOUD_MAX_BYTES = 200 * 1024 * 1024
_DONE = {'completed', 'complete', 'done', 'success', 'succeeded', 'finished'}
_FAILED = {'failed', 'failure', 'error', 'cancelled', 'canceled'}


class MinerUError(ModuleRunError):
    pass


class MinerUClient:
    endpoint_type = ''

    def __init__(self, api_url: str, api_key: str = '', backend: str = '', lang: str = 'en',
                 timeout_s: float = 600, poll_interval_s: float = 3, max_pages_per_request: int = 0,
                 session: Optional[requests.Session] = None, ocr_mode: str = 'auto'):
        self.api_url = (api_url or '').strip().rstrip('/')
        self.api_key = (api_key or '').strip()
        self.backend = (backend or '').strip()
        self.ocr_mode = (ocr_mode or 'auto').strip().lower()
        if self.ocr_mode not in OCR_MODES:
            self.ocr_mode = 'auto'
        self.lang = lang or 'en'
        self.timeout_s = float(timeout_s)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.max_pages = int(max_pages_per_request or 0)
        self.per_page_s = 240.0   # extra wait per page: a CPU server needs minutes for a scanned page
        self._n_pages = 1         # pages of the request being waited for
        self.session = session or requests.Session()
        if not self.api_url:
            raise MinerUError('MinerU: api_url is empty.')

    # ---- helpers -------------------------------------------------------------------
    def task_limit(self) -> float:
        """How long to wait for one request: ``timeout_s`` plus ``per_page_s`` per further page
        (a fixed 900 s gave up on 10 scanned pages that a CPU server parsed in 28 min).

        >>> c = MinerUClient('http://x', timeout_s=900); c._n_pages = 10; c.task_limit()
        3060.0
        """
        return self.timeout_s + self.per_page_s * max(0, self._n_pages - 1)

    def headers(self) -> Dict[str, str]:
        return {'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}

    def _check_stop(self, stop_event) -> None:
        if stop_event is not None and stop_event.is_set():
            raise MinerUError('MinerU: stopped.')

    def _req(self, method: str, url: str, **kw) -> requests.Response:
        """A busy local server (CPU inference) sometimes drops a status poll; GETs are
        retried a few times before the whole parse is given up."""
        kw.setdefault('timeout', min(self.timeout_s, 120))
        waits = (2.0, 5.0, 10.0) if method.upper() == 'GET' else ()
        for attempt in range(len(waits) + 1):
            try:
                return self.session.request(method, url, **kw)
            except requests.RequestException as e:
                # a refused connection (no server) fails at once; a dropped one is retried
                dropped = isinstance(e, (requests.Timeout, requests.exceptions.ChunkedEncodingError)) \
                    or 'Connection aborted' in str(e) or 'RemoteDisconnected' in str(e)
                if attempt == len(waits) or not dropped:
                    raise MinerUError(f'MinerU: cannot reach {url}: {e}') from e
                time.sleep(waits[attempt])

    @staticmethod
    def _json(r: requests.Response, what: str) -> Dict:
        if r.status_code in (401, 403):
            raise MinerUError(f'MinerU {what}: unauthorized ({r.status_code}). Check the API key.')
        if r.status_code >= 400:
            raise MinerUError(f'MinerU {what}: HTTP {r.status_code}: {r.text[:300]}')
        try:
            return r.json()
        except ValueError as e:
            raise MinerUError(f'MinerU {what}: reply is not JSON: {r.text[:200]}') from e

    def health(self) -> Dict:
        raise NotImplementedError

    # ---- whole-file parse with optional chunking ----------------------------------------
    def parse(self, pdf_path: str, stop_event=None, progress: Optional[Callable[[str], None]] = None,
              chunk_dir: Optional[str] = None) -> Dict:
        """Parse the file, ``max_pages`` pages per request. With ``chunk_dir`` every chunk's
        result is kept there as it arrives, so a run stopped or failed halfway through a book
        resumes after the last finished chunk."""
        doc = fitz.open(pdf_path)
        n = doc.page_count
        chunks = self._chunks(pdf_path, n)
        if len(chunks) == 1:
            doc.close()
            self._n_pages = n
            return self._parse_file(pdf_path, open(pdf_path, 'rb').read(), stop_event)
        merged: Dict = {}
        for a, b in chunks:
            self._check_stop(stop_event)
            part = osp.join(chunk_dir, f'p{a + 1}-{b}.json') if chunk_dir else None
            mid = None
            if part and osp.exists(part):
                try:
                    with open(part, 'r', encoding='utf8') as f:
                        mid = json.load(f)
                except ValueError:
                    mid = None
            if mid is None:
                if progress:
                    progress(f'MinerU pages {a + 1}-{b}')
                sub = fitz.open()
                sub.insert_pdf(doc, from_page=a, to_page=b - 1)
                data = sub.tobytes(garbage=3, deflate=True)
                sub.close()
                name = f'{osp.splitext(osp.basename(pdf_path))[0]}_p{a + 1}-{b}.pdf'
                self._n_pages = b - a
                mid = self._parse_file(name, data, stop_event)
                if part:
                    os.makedirs(chunk_dir, exist_ok=True)
                    with open(part + '.tmp', 'w', encoding='utf8') as f:
                        json.dump(mid, f, ensure_ascii=False)
                    os.replace(part + '.tmp', part)
            merge_middle(merged, mid, a)
        doc.close()
        return merged

    def _chunks(self, pdf_path: str, n: int) -> List[Tuple[int, int]]:
        per = self.max_pages if self.max_pages > 0 else n
        return [(a, min(n, a + per)) for a in range(0, n, max(1, per))] or [(0, n)]

    def _parse_file(self, name_or_path: str, data: bytes, stop_event) -> Dict:
        raise NotImplementedError

    # ---- result decoding --------------------------------------------------------------
    @staticmethod
    def middle_from_results(payload: Dict) -> Dict:
        """``{"results": {name: {"middle_json": str|dict}}}`` (or the inner dict) -> middle."""
        res = payload.get('results', payload) if isinstance(payload, dict) else {}
        if isinstance(res, dict) and 'pdf_info' in res:
            return res
        cands = list(res.values()) if isinstance(res, dict) else list(res or [])
        for item in cands:
            if not isinstance(item, dict):
                continue
            mid = item.get('middle_json')
            if isinstance(mid, str):
                try:
                    mid = json.loads(mid)
                except ValueError:
                    mid = None
            if isinstance(mid, dict) and 'pdf_info' in mid:
                return mid
        raise MinerUError('MinerU: reply has no middle_json (is return_middle_json supported by this server?).')

    @staticmethod
    def middle_from_zip(blob: bytes) -> Dict:
        try:
            zf = zipfile.ZipFile(io.BytesIO(blob))
        except zipfile.BadZipFile as e:
            raise MinerUError('MinerU: result is not a zip file.') from e
        names = zf.namelist()
        pick = ([n for n in names if osp.basename(n) == 'middle_json.json']
                or [n for n in names if n.endswith('_middle.json') or osp.basename(n) == 'middle.json']
                or [n for n in names if osp.basename(n) == 'layout.json'])
        if not pick:
            raise MinerUError(f'MinerU: zip has no middle_json.json/middle.json/layout.json ({names[:8]}).')
        return json.loads(zf.read(sorted(pick, key=len)[0]).decode('utf8'))


def merge_middle(dst: Dict, mid: Dict, page_offset: int) -> Dict:
    """Append one chunk's middle JSON (either schema) to ``dst`` with page indices shifted."""
    if 'pdf_info' in mid:
        dst.setdefault('pdf_info', [])
        for k, info in enumerate(mid.get('pdf_info') or []):
            info = dict(info)
            info['page_idx'] = page_offset + int(info.get('page_idx', k))
            dst['pdf_info'].append(info)
    if 'pages' in mid:
        dst.setdefault('pages', [])
        for k, p in enumerate(mid.get('pages') or []):
            p = dict(p)
            p['page_idx'] = page_offset + int(p.get('page_idx', k))
            dst['pages'].append(p)
        lay = ((mid.get('extensions') or {}).get('docvortex_layout') or {}).get('pages') or []
        ext = dst.setdefault('extensions', {}).setdefault('docvortex_layout', {'version': 1, 'pages': []})
        for k, p in enumerate(lay):
            p = dict(p)
            p['page_idx'] = page_offset + int(p.get('page_idx', k))
            ext['pages'].append(p)
    for k, v in mid.items():
        if k not in ('pdf_info', 'pages', 'extensions'):
            dst.setdefault(k, v)
    return dst


class V1TasksClient(MinerUClient):
    """``mineru-api`` >= 4.x: ``/v1/tasks`` with a separate upload step."""
    endpoint_type = 'local_v1'

    def _base(self) -> str:
        return self.api_url[:-3] if self.api_url.endswith('/v1') else self.api_url

    def _abs(self, url: str) -> str:
        return url if url.startswith(('http://', 'https://')) else self._base() + '/' + url.lstrip('/')

    def health(self) -> Dict:
        return self._json(self._req('GET', self._base() + '/v1/health', headers=self.headers()), 'health')

    def tiers(self) -> List[str]:
        js = self._json(self._req('GET', self._base() + '/v1/tiers', headers=self.headers()), 'tiers')
        return [str(t.get('id')) for t in js.get('data') or [] if isinstance(t, dict)]

    def _body(self, name: str, data: bytes) -> Dict:
        body = {'files': [{'file_name': name, 'bytes': len(data), 'sha256sum': hashlib.sha256(data).hexdigest()}],
                'ocr_mode': self.ocr_mode, 'output_formats': ['default']}
        if self.backend:
            body['tier'] = self.backend
        return body

    def _parse_file(self, name_or_path: str, data: bytes, stop_event) -> Dict:
        self._check_stop(stop_event)
        name = osp.basename(name_or_path)
        js = self._json(self._req('POST', self._base() + '/v1/tasks', json=self._body(name, data),
                                  headers=self.headers()), 'create task')
        tid = js.get('task_id')
        files = js.get('files') or []
        if not tid or not files:
            raise MinerUError(f'MinerU: unexpected task reply {str(js)[:200]}')
        up = files[0].get('upload') or {}
        if up.get('url'):
            hdr = dict(up.get('headers') or {'Content-Type': 'application/octet-stream'})
            if self._abs(up['url']).startswith(self._base()):
                hdr.update(self.headers())  # our own server: send the key; presigned storage: don't
            r = self._req('PUT', self._abs(up['url']), data=data, headers=hdr, timeout=self.timeout_s)
            if r.status_code >= 400:
                raise MinerUError(f'MinerU upload: HTTP {r.status_code}: {r.text[:200]}')
        t0 = time.time()
        while True:
            self._check_stop(stop_event)
            st = self._json(self._req('GET', f'{self._base()}/v1/tasks/{tid}', headers=self.headers()), 'task status')
            status = str(st.get('status', '')).lower()
            if status in ('completed', 'partial'):
                break
            if status in ('failed', 'canceled', 'cancelled'):
                errs = [f.get('error') for f in st.get('files') or [] if f.get('error')]
                raise MinerUError(f'MinerU task {tid} {status}: {errs[0] if errs else st.get("error") or ""}')
            if time.time() - t0 > self.task_limit():
                self._req('POST', f'{self._base()}/v1/tasks/{tid}/cancel', headers=self.headers())
                raise MinerUError(f'MinerU task {tid}: timeout after {self.task_limit():.0f}s')
            time.sleep(self.poll_interval_s)
        f = (st.get('files') or [{}])[0]
        if not f.get('result_url'):
            raise MinerUError(f'MinerU task {tid}: no result ({f.get("status")}: {f.get("error") or ""})')
        r = self._req('GET', self._abs(f['result_url']), headers=self.headers(), timeout=self.timeout_s)
        if r.status_code == 404:
            raise MinerUError(f'MinerU task {tid}: result expired (404). Raise --retention-seconds.')
        if r.status_code >= 400:
            raise MinerUError(f'MinerU result: HTTP {r.status_code}: {r.text[:200]}')
        return self.middle_from_zip(r.content)


class FileParseV1Client(V1TasksClient):
    """``mineru-file-parse`` gateway: one multipart request, 200 zip or 202 + polling."""
    endpoint_type = 'file_parse_v1'

    def health(self) -> Dict:
        # the gateway has no health route; an unknown request id must give a JSON 404
        r = self._req('GET', self._base() + '/v1/file_parse/healthcheck00', headers=self.headers())
        if r.status_code in (401, 403):
            raise MinerUError('MinerU file_parse: unauthorized. Check the API key.')
        if r.status_code >= 500 or 'json' not in r.headers.get('content-type', ''):
            raise MinerUError(f'MinerU file_parse: unexpected reply HTTP {r.status_code}')
        return {'status': 'reachable', 'http': r.status_code}

    def _parse_file(self, name_or_path: str, data: bytes, stop_event) -> Dict:
        self._check_stop(stop_event)
        rid = uuid.uuid4().hex
        form = {'request_id': rid, 'ocr_mode': self.ocr_mode, 'output_formats': 'default',
                'wait_timeout': str(int(max(0, min(3600, self.timeout_s))))}
        if self.backend:
            form['tier'] = self.backend
        files = {'file': (osp.basename(name_or_path), data, 'application/pdf')}
        r = self._req('POST', self._base() + '/v1/file_parse', files=files, data=form, headers=self.headers(),
                      timeout=self.task_limit() + 60)
        t0 = time.time()
        while r.status_code == 202:
            js = self._json(r, 'file_parse')
            if js.get('error'):
                raise MinerUError(f'MinerU file_parse: {js["error"]}')
            st = str(js.get('status', '')).lower()
            if st in ('completed', 'partial') and js.get('result_url'):
                r = self._req('GET', self._abs(js['result_url']), headers=self.headers(), timeout=self.timeout_s)
                break
            if st in ('failed', 'canceled', 'cancelled'):
                raise MinerUError(f'MinerU file_parse {rid} {st}')
            self._check_stop(stop_event)
            if time.time() - t0 > self.task_limit():
                raise MinerUError(f'MinerU file_parse {rid}: timeout after {self.task_limit():.0f}s')
            time.sleep(self.poll_interval_s)
            r = self._req('GET', self._abs(js.get('status_url') or f'/v1/file_parse/{rid}'), headers=self.headers())
            if r.status_code == 200 and 'json' in r.headers.get('content-type', ''):
                r.status_code = 202  # status payload: keep polling through the same branch
        if r.status_code >= 400:
            raise MinerUError(f'MinerU file_parse: HTTP {r.status_code}: {r.text[:300]}')
        return self.middle_from_zip(r.content)


class _LocalBase(MinerUClient):
    _prefix: Optional[str] = None

    def _form(self) -> Dict[str, str]:
        f = {'return_middle_json': 'true', 'return_md': 'false', 'return_content_list': 'false',
             'return_model_output': 'false', 'parse_method': self.ocr_mode, 'lang_list': self.lang}
        if self.backend:
            f['backend'] = self.backend
        return f

    def _url(self, path: str) -> str:
        """Find the route prefix once ('' or '/v1'); an api_url that already ends with /v1 wins."""
        if self._prefix is None:
            self._prefix = ''
            if not self.api_url.endswith('/v1'):
                r = self._req('GET', self.api_url + '/health')
                if r.status_code == 404:
                    r2 = self._req('GET', self.api_url + '/v1/health')
                    if r2.status_code < 400:
                        self._prefix = '/v1'
        return self.api_url + self._prefix + path

    def health(self) -> Dict:
        return self._json(self._req('GET', self._url('/health'), headers=self.headers()), 'health')

    @staticmethod
    def _hint_404(r: requests.Response) -> None:
        if r.status_code in (404, 405):
            raise MinerUError(f'MinerU: {r.request.method} {r.url} -> HTTP {r.status_code}. This endpoint type is for '
                              'MinerU <= 3.x; for mineru-api >= 4 choose "auto" or "local_v1".')


class LocalSyncClient(_LocalBase):
    endpoint_type = 'local_sync'

    def _parse_file(self, name_or_path: str, data: bytes, stop_event) -> Dict:
        self._check_stop(stop_event)
        files = {'files': (osp.basename(name_or_path), data, 'application/pdf')}
        r = self._req('POST', self._url('/file_parse'), files=files, data=self._form(), headers=self.headers(),
                      timeout=self.task_limit())
        self._hint_404(r)
        return self.middle_from_results(self._json(r, 'file_parse'))


class LocalAsyncClient(_LocalBase):
    endpoint_type = 'local_async'

    def _parse_file(self, name_or_path: str, data: bytes, stop_event) -> Dict:
        self._check_stop(stop_event)
        files = {'files': (osp.basename(name_or_path), data, 'application/pdf')}
        r = self._req('POST', self._url('/tasks'), files=files, data=self._form(), headers=self.headers())
        self._hint_404(r)
        js = self._json(r, 'submit task')
        tid = js.get('task_id') or (js.get('data') or {}).get('task_id')
        if not tid:
            raise MinerUError(f'MinerU: no task_id in reply: {str(js)[:200]}')
        t0 = time.time()
        while True:
            self._check_stop(stop_event)
            st = self._json(self._req('GET', self._url(f'/tasks/{tid}'), headers=self.headers()), 'task status')
            status = str(st.get('status') or st.get('state') or (st.get('data') or {}).get('status') or '').lower()
            if status in _DONE:
                break
            if status in _FAILED:
                raise MinerUError(f'MinerU task {tid} failed: {st.get("error") or st.get("message") or st}')
            if time.time() - t0 > self.task_limit():
                raise MinerUError(f'MinerU task {tid}: timeout after {self.task_limit():.0f}s')
            time.sleep(self.poll_interval_s)
        r = self._req('GET', self._url(f'/tasks/{tid}/result'), headers=self.headers(), timeout=self.timeout_s)
        if r.status_code == 404:
            raise MinerUError(f'MinerU task {tid}: result expired (404). Increase MINERU_API_TASK_RETENTION_SECONDS.')
        ctype = r.headers.get('content-type', '')
        if 'zip' in ctype or r.content[:2] == b'PK':
            return self.middle_from_zip(r.content)
        return self.middle_from_results(self._json(r, 'task result'))


class CloudV4Client(MinerUClient):
    endpoint_type = 'cloud_v4'

    def __init__(self, api_url: str, *a, **kw):
        super().__init__(api_url or 'https://mineru.net/api/v4', *a, **kw)
        if not self.api_key:
            raise MinerUError('MinerU cloud needs an API token (mineru.net → API管理). The key is empty.')
        if self.max_pages <= 0 or self.max_pages > CLOUD_MAX_PAGES:
            self.max_pages = CLOUD_MAX_PAGES

    def health(self) -> Dict:
        # no health route on the cloud API; an empty batch query proves token + reachability
        r = self._req('GET', self.api_url + '/extract-results/batch/healthcheck', headers=self.headers())
        if r.status_code in (401, 403):
            raise MinerUError('MinerU cloud: unauthorized. Check the token.')
        return {'status': 'reachable', 'http': r.status_code}

    def _chunks(self, pdf_path: str, n: int):
        per = self.max_pages
        size = osp.getsize(pdf_path)
        if size > CLOUD_MAX_BYTES:  # rough split by average page size
            per = max(1, min(per, int(n * (CLOUD_MAX_BYTES * 0.9) / size)))
        return [(a, min(n, a + per)) for a in range(0, n, per)] or [(0, n)]

    def _parse_file(self, name_or_path: str, data: bytes, stop_event) -> Dict:
        name = osp.basename(name_or_path)
        body = {'files': [{'name': name, 'data_id': name}], 'language': self.lang}
        if self.ocr_mode == 'ocr':
            body['files'][0]['is_ocr'] = True
        if self.backend:
            body['model_version'] = self.backend
        js = self._json(self._req('POST', self.api_url + '/file-urls/batch', json=body,
                                  headers={**self.headers(), 'Content-Type': 'application/json'}), 'file-urls/batch')
        if js.get('code') not in (0, None):
            raise MinerUError(f'MinerU cloud: {js.get("msg") or js}')
        d = js.get('data') or {}
        bid, urls = d.get('batch_id'), d.get('file_urls') or []
        if not bid or not urls:
            raise MinerUError(f'MinerU cloud: unexpected reply {str(js)[:200]}')
        # presigned storage URL: no auth header, no Content-Type (signature would not match)
        r = self._req('PUT', urls[0], data=data, timeout=self.timeout_s)
        if r.status_code >= 400:
            raise MinerUError(f'MinerU cloud upload: HTTP {r.status_code}: {r.text[:200]}')
        t0 = time.time()
        while True:
            self._check_stop(stop_event)
            st = self._json(self._req('GET', f'{self.api_url}/extract-results/batch/{bid}', headers=self.headers()),
                            'extract-results')
            rows = (st.get('data') or {}).get('extract_result') or []
            row = next((x for x in rows if x.get('file_name') == name), rows[0] if rows else {})
            state = str(row.get('state', '')).lower()
            if state == 'done':
                break
            if state == 'failed':
                raise MinerUError(f'MinerU cloud failed: {row.get("err_msg") or row}')
            if time.time() - t0 > self.task_limit():
                raise MinerUError(f'MinerU cloud: timeout after {self.task_limit():.0f}s (state {state or "?"})')
            time.sleep(self.poll_interval_s)
        r = self._req('GET', row['full_zip_url'], timeout=self.timeout_s)
        if r.status_code >= 400:
            raise MinerUError(f'MinerU cloud download: HTTP {r.status_code}')
        return self.middle_from_zip(r.content)


_CLIENTS = {'local_v1': V1TasksClient, 'file_parse_v1': FileParseV1Client, 'local_sync': LocalSyncClient,
            'local_async': LocalAsyncClient, 'cloud_v4': CloudV4Client}


def detect_endpoint_type(api_url: str, api_key: str = '', session: Optional[requests.Session] = None) -> str:
    """``auto``: a MinerU >= 4 server answers ``/v1/health`` with a version; mineru.net is the
    cloud API; anything else is treated as a legacy (<= 3.x) ``/file_parse`` server."""
    url = (api_url or '').strip().rstrip('/')
    if 'mineru.net' in url:
        return 'cloud_v4'
    base = url[:-3] if url.endswith('/v1') else url
    s = session or requests.Session()
    hdr = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    try:
        r = s.get(base + '/v1/health', headers=hdr, timeout=10)
        if r.status_code < 400 and 'json' in r.headers.get('content-type', ''):
            ver = str(r.json().get('version', ''))
            if ver[:1].isdigit() and int(ver.split('.')[0]) >= 4:
                return 'local_v1'
        if r.status_code in (401, 403):
            return 'local_v1'
        r = s.get(base + '/v1/file_parse/healthcheck00', headers=hdr, timeout=10)
        if r.status_code == 404 and 'json' in r.headers.get('content-type', '') and 'error' in r.text:
            return 'file_parse_v1'
    except (requests.RequestException, ValueError) as e:
        raise MinerUError(f'MinerU: cannot reach {base}: {e}') from e
    return 'local_sync'


def make_client(endpoint_type: str, **kw) -> MinerUClient:
    if endpoint_type == 'auto':
        endpoint_type = detect_endpoint_type(kw.get('api_url', ''), kw.get('api_key', ''), kw.get('session'))
        LOGGER.info(f'MinerU endpoint auto-detected: {endpoint_type}')
    cls = _CLIENTS.get(endpoint_type)
    if cls is None:
        raise MinerUError(f'MinerU: unknown endpoint type {endpoint_type!r} (use {", ".join(ENDPOINT_TYPES)})')
    return cls(**kw)
