"""Codex: use a ChatGPT plan instead of an API key (BT ``modules/codex.py``, rewritten
synchronously with ``requests``).

Sign-in is the Codex CLI's OAuth flow (PKCE, callback on ``http://localhost:1455``); the
tokens are kept in ``config/codex/auth.json`` (encrypted with a key in the Windows
credential vault when ``keyring`` + ``cryptography`` are installed, else readable only by
this user) and refreshed before they expire. Existing Codex CLI credentials
(``~/.codex/auth.json``) can be imported instead of signing in again.

Requests go to the ChatGPT Codex backend's Responses API (server-sent events); chat
messages in the OpenAI format (system / user / assistant, text and ``image_url`` parts) are
mapped to Responses input, so the OCR / translator / inpaint code is the same as for an
API provider (:class:`CodexClient` has the ``chat`` signature of ``LLMClient``).
Tokens and request bodies never reach the log.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import os.path as osp
import re
import secrets
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlsplit

from pdftranslator.utils import shared
from pdftranslator.utils.logger import logger as LOGGER

API_URL = 'https://chatgpt.com/backend-api/codex'
AUTH_URL = 'https://auth.openai.com'
CLIENT_ID = 'app_EMoamEEZ73f0CkXaXp7hrann'
CLIENT_VERSION = '0.159.0'
_KEYRING_SERVICE = 'PDFTranslator Codex'


class CodexError(RuntimeError):
    pass


class CodexSignInRequired(CodexError):
    def __init__(self, msg: str = 'Sign in to ChatGPT first (Settings > LLM providers > Codex).'):
        super().__init__(msg)


def _jwt_claims(token: str) -> Dict:
    """
    >>> tok = 'x.' + base64.urlsafe_b64encode(json.dumps({'exp': 5}).encode()).decode().rstrip('=') + '.y'
    >>> _jwt_claims(tok)
    {'exp': 5}
    >>> _jwt_claims('bad')
    {}
    """
    try:
        payload = token.split('.')[1]
        d = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
        return d if isinstance(d, dict) else {}
    except (ValueError, IndexError, UnicodeDecodeError):
        return {}


def _vault_key(create: bool) -> Optional[bytes]:
    """Fernet key kept in the OS credential store, or None (no keyring / cryptography)."""
    try:
        import keyring
        from cryptography.fernet import Fernet
        key = keyring.get_password(_KEYRING_SERVICE, 'auth-key')
        if key is None and create:
            key = Fernet.generate_key().decode('ascii')
            keyring.set_password(_KEYRING_SERVICE, 'auth-key', key)
            if keyring.get_password(_KEYRING_SERVICE, 'auth-key') != key:
                return None
        return key.encode('ascii') if key else None
    except Exception:
        return None


class CodexAccount:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cred: Optional[Dict] = None
        self._loaded = False

    @staticmethod
    def path() -> str:
        return osp.join(osp.dirname(shared.CONFIG_PATH), 'codex', 'auth.json')

    # ---- storage ----------------------------------------------------------------------
    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        p = self.path()
        if not osp.exists(p):
            return
        try:
            with open(p, 'r', encoding='utf8') as f:
                data = json.load(f)
            if data.get('storage') == 'vault':
                from cryptography.fernet import Fernet
                key = _vault_key(False)
                if key is None:
                    raise CodexError('the credential vault key is missing')
                data = json.loads(Fernet(key).decrypt(data['value'].encode('ascii')))
            elif data.get('storage') == 'plain':
                data = data['value']
            if self._valid(data):
                self._cred = data
        except Exception as e:
            LOGGER.warning(f'Codex credentials unreadable ({type(e).__name__}); sign in again.')

    def _save(self) -> None:
        p = self.path()
        os.makedirs(osp.dirname(p), exist_ok=True)
        plain = json.dumps(self._cred)
        key = _vault_key(True)
        if key is not None:
            from cryptography.fernet import Fernet
            data = {'storage': 'vault', 'value': Fernet(key).encrypt(plain.encode('utf8')).decode('ascii')}
        else:
            data = {'storage': 'plain', 'value': self._cred}
        fd, tmp = tempfile.mkstemp(prefix='.auth-', dir=osp.dirname(p))
        try:
            with os.fdopen(fd, 'w', encoding='utf8') as f:
                json.dump(data, f)
            os.replace(tmp, p)
        finally:
            if osp.exists(tmp):
                os.unlink(tmp)

    @staticmethod
    def _valid(d) -> bool:
        return isinstance(d, dict) and all(isinstance(d.get(k), str) and d[k]
                                           for k in ('access_token', 'refresh_token', 'account_id'))

    # ---- state --------------------------------------------------------------------------
    def signed_in(self) -> bool:
        with self._lock:
            self._load()
            return self._cred is not None

    def label(self) -> str:
        with self._lock:
            self._load()
            return (self._cred or {}).get('email', '') if self._cred else ''

    def _update(self, payload: Dict, previous: Optional[Dict] = None) -> None:
        c = dict(previous or {})
        for k in ('access_token', 'refresh_token', 'id_token'):
            if isinstance(payload.get(k), str) and payload[k]:
                c[k] = payload[k]
        idc, acc = _jwt_claims(c.get('id_token', '')), _jwt_claims(c.get('access_token', ''))
        auth = idc.get('https://api.openai.com/auth', {}) or {}
        aauth = acc.get('https://api.openai.com/auth', {}) or {}
        c['account_id'] = auth.get('chatgpt_account_id') or aauth.get('chatgpt_account_id') or c.get('account_id', '')
        c['email'] = idc.get('email') or c.get('email', '')
        exp = acc.get('exp')
        c['expires_at'] = float(exp) if isinstance(exp, (int, float)) else time.time() + float(payload.get('expires_in') or 3600)
        if not self._valid(c):
            raise CodexError('ChatGPT returned incomplete credentials; sign in again.')
        self._cred = c
        self._save()

    def tokens(self, force_refresh: bool = False) -> Dict:
        import requests
        with self._lock:
            self._load()
            if self._cred is None:
                raise CodexSignInRequired()
            c = self._cred
            if force_refresh or float(c.get('expires_at', 0)) <= time.time() + 60:
                r = requests.post(AUTH_URL + '/oauth/token', timeout=30, data={
                    'grant_type': 'refresh_token', 'refresh_token': c['refresh_token'], 'client_id': CLIENT_ID})
                if r.status_code in (400, 401):
                    self._cred = None
                    raise CodexSignInRequired('The ChatGPT sign-in expired; sign in again.')
                if not r.ok:
                    raise CodexError(f'Token refresh failed (HTTP {r.status_code}).')
                self._update(r.json(), c)
            return dict(self._cred)

    # ---- sign-in ------------------------------------------------------------------------
    def login(self, show_url: Callable[[str], None] = webbrowser.open, timeout: float = 180,
              stop_event: Optional[threading.Event] = None) -> str:
        """Browser sign-in; returns the account e-mail. Blocks until the callback arrives."""
        import requests
        state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode('ascii')).digest()).decode('ascii').rstrip('=')
        result: Dict[str, str] = {}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                u = urlsplit(self.path)
                q = parse_qs(u.query)
                ok = u.path == '/auth/callback' and secrets.compare_digest(q.get('state', [''])[0], state)
                if ok and q.get('code'):
                    result['code'] = q['code'][0]
                    msg = 'Signed in. Return to PDF Translator.'
                elif ok and q.get('error'):
                    result['error'] = q['error'][0]
                    msg = 'Sign-in was declined.'
                else:
                    msg = 'Invalid sign-in callback.'
                body = msg.encode('utf8')
                self.send_response(200 if ok else 400)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):  # keep the code out of the log
                pass

        server = None
        for port in (1455, 1457):
            try:
                server = HTTPServer(('127.0.0.1', port), Handler)
                break
            except OSError:
                continue
        if server is None:
            raise CodexError('Sign-in needs localhost port 1455 or 1457; close another sign-in window and retry.')
        server.timeout = 0.5
        redirect = f'http://localhost:{port}/auth/callback'
        show_url(AUTH_URL + '/oauth/authorize?' + urlencode({
            'response_type': 'code', 'client_id': CLIENT_ID, 'redirect_uri': redirect,
            'scope': 'openid profile email offline_access', 'code_challenge': challenge,
            'code_challenge_method': 'S256', 'id_token_add_organizations': 'true',
            'codex_cli_simplified_flow': 'true', 'state': state, 'originator': 'codex_cli_rs'}))
        end = time.time() + timeout
        try:
            while not result and time.time() < end:
                if stop_event is not None and stop_event.is_set():
                    raise CodexError('Sign-in cancelled.')
                server.handle_request()
        finally:
            server.server_close()
        if 'error' in result:
            raise CodexError('ChatGPT sign-in was declined.')
        if 'code' not in result:
            raise CodexError('ChatGPT sign-in timed out.')
        r = requests.post(AUTH_URL + '/oauth/token', timeout=30, data={
            'grant_type': 'authorization_code', 'client_id': CLIENT_ID, 'redirect_uri': redirect,
            'code': result['code'], 'code_verifier': verifier})
        if not r.ok:
            raise CodexError(f'Sign-in failed (HTTP {r.status_code}).')
        with self._lock:
            self._loaded = True
            self._update(r.json())
            return self._cred.get('email', '')

    def import_codex_cli(self, path: str = '') -> str:
        """Take the tokens of a signed-in Codex CLI (``~/.codex/auth.json``)."""
        path = path or osp.join(osp.expanduser('~'), '.codex', 'auth.json')
        with open(path, 'r', encoding='utf8') as f:
            data = json.load(f)
        tok = data.get('tokens') or {}
        if not tok.get('refresh_token'):
            raise CodexError('No ChatGPT sign-in in the Codex CLI file (API-key mode is not supported).')
        with self._lock:
            self._loaded = True
            self._update({k: tok.get(k) for k in ('access_token', 'refresh_token', 'id_token')},
                         {'account_id': tok.get('account_id', '')})
            return self._cred.get('email', '')

    def logout(self) -> None:
        with self._lock:
            self._cred = None
            self._loaded = True
            try:
                os.remove(self.path())
            except FileNotFoundError:
                pass
            try:
                import keyring
                keyring.delete_password(_KEYRING_SERVICE, 'auth-key')
            except Exception:
                pass

    def models(self) -> List[str]:
        """Model slugs the account can use (the Codex model catalog)."""
        import requests
        r = requests.get(API_URL + '/models', params={'client_version': CLIENT_VERSION},
                         headers=_headers(self.tokens()), timeout=30)
        if r.status_code == 401:
            raise CodexSignInRequired()
        if not r.ok:
            raise CodexError(f'Model list failed (HTTP {r.status_code}).')
        out = []
        for m in (r.json() or {}).get('models', []):
            if isinstance(m, dict) and isinstance(m.get('slug'), str) and m.get('visibility', 'list') == 'list':
                out.append(m['slug'])
        return out


account = CodexAccount()


def _headers(tokens: Dict, session: str = '', model: str = '') -> Dict[str, str]:
    h = {'Authorization': 'Bearer ' + tokens['access_token'], 'ChatGPT-Account-Id': tokens['account_id'],
         'originator': 'codex_cli_rs', 'version': CLIENT_VERSION,
         'User-Agent': f'codex_cli_rs/{CLIENT_VERSION} (PDFTranslator)', 'Accept': 'application/json'}
    if session:
        h.update({'session_id': session, 'Accept': 'text/event-stream', 'Content-Type': 'application/json',
                  'OpenAI-Beta': 'responses=experimental'})
    if model and re.fullmatch(r'[\x20-\x7e]+', model):
        h['x-codex-routing-hint'] = 'model=' + model
    return h


def to_responses_input(messages: List[Dict]) -> Tuple[str, List[Dict]]:
    """Chat-completions messages -> (instructions, Responses input items).

    >>> to_responses_input([{'role': 'system', 'content': 'be brief'},
    ...                     {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'},
    ...                      {'type': 'image_url', 'image_url': {'url': 'data:x'}}]}])
    ('be brief', [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}, {'type': 'input_image', 'image_url': 'data:x'}]}])
    """
    instr, items = [], []
    for m in messages:
        role, content = m['role'], m.get('content', '')
        if role in ('system', 'developer'):
            instr.append(content if isinstance(content, str) else ' '.join(p.get('text', '') for p in content))
            continue
        parts = [{'type': 'text', 'text': content}] if isinstance(content, str) else content
        out = []
        for p in parts:
            if p['type'] == 'text':
                out.append({'type': 'output_text' if role == 'assistant' else 'input_text', 'text': p['text']})
            elif p['type'] == 'image_url' and role == 'user':
                ip = {'type': 'input_image', 'image_url': p['image_url']['url']}
                if p['image_url'].get('detail') in ('auto', 'low', 'high'):
                    ip['detail'] = p['image_url']['detail']
                out.append(ip)
        items.append({'type': 'message', 'role': role, 'content': out})
    return '\n\n'.join(instr), items


def _read_sse(resp) -> Dict:
    data: List[str] = []
    items: List[Dict] = []
    for raw in resp.iter_lines(decode_unicode=True):
        line = raw or ''
        if line.startswith('data:'):
            data.append(line[5:].lstrip())
            continue
        if line or not data:
            continue
        payload, data = '\n'.join(data), []
        if payload == '[DONE]':
            break
        ev = json.loads(payload)
        kind = ev.get('type')
        if kind == 'response.output_item.done':
            items.append(ev.get('item') or {})
        elif kind in ('response.completed', 'response.done'):
            res = ev.get('response') or {}
            if res.get('status', 'completed') != 'completed':
                raise CodexError(f'Codex response {res.get("status")}.')
            if not res.get('output'):
                res['output'] = items
            return res
        elif kind == 'response.incomplete':
            raise CodexError('Codex output was cut short (too long); reduce the request.')
        elif kind in ('response.failed', 'error'):
            err = (ev.get('response') or ev).get('error') or ev
            msg = str(err.get('message', '')) if isinstance(err, dict) else str(err)
            if re.search(r'usage limit|quota', msg, re.I):
                raise CodexError('The ChatGPT plan reached its Codex usage limit.')
            raise CodexError(f'Codex error: {msg[:300]}')
    raise CodexError('Codex response ended before completion.')


class CodexClient:
    """``LLMClient``-compatible client for the Codex backend."""

    def __init__(self, model: str, timeout: float = 300, max_retries: int = 3, effort: str = '', proxy: str = ''):
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.effort = effort
        proxy = (proxy or '').strip()
        self.proxies = {'http': proxy, 'https': proxy} if proxy else None
        self.session = str(uuid.uuid4())

    def _payload(self, messages: List[Dict], response_format: Optional[Dict]) -> Dict:
        instructions, items = to_responses_input(messages)
        body = {'model': self.model, 'instructions': instructions or 'You are a helpful assistant.',
                'input': items, 'tools': [], 'tool_choice': 'none', 'store': False, 'stream': True,
                'prompt_cache_key': self.session}
        if self.effort and self.effort != 'auto':
            body['reasoning'] = {'effort': self.effort}
        if response_format and response_format.get('type') == 'json_schema':
            body['text'] = {'format': {'type': 'json_schema', **response_format['json_schema']}}
        return body

    def chat(self, messages: List[Dict], json_mode: bool = False, stop_event=None, max_tokens=None,
             response_format: Optional[Dict] = None, extra=None, query=None) -> str:
        import requests
        if not self.model:
            raise CodexError('Codex model is empty.')
        body = self._payload(messages, response_format)
        last = None
        refresh = False
        for attempt in range(self.max_retries):
            if stop_event is not None and stop_event.is_set():
                raise CodexError('stopped')
            tok = account.tokens(force_refresh=refresh)
            try:
                with requests.post(API_URL + '/responses', headers=_headers(tok, self.session, self.model), json=body,
                                   stream=True, timeout=self.timeout, proxies=self.proxies) as r:
                    if r.status_code == 401 and not refresh:
                        refresh = True
                        continue
                    if r.status_code == 401:
                        raise CodexSignInRequired('The ChatGPT sign-in was rejected; sign in again.')
                    if r.status_code == 429:
                        raise CodexError('Codex rate limit / usage limit reached.')
                    if not r.ok:
                        detail = ''
                        try:
                            detail = str((r.json().get('detail') or r.json().get('error') or ''))[:200]
                        except Exception:
                            pass
                        raise CodexError(f'Codex HTTP {r.status_code} {detail}'.strip())
                    res = _read_sse(r)
            except (CodexSignInRequired,) as e:
                raise
            except CodexError as e:
                last = e
                if 'usage limit' in str(e) or 'HTTP 4' in str(e):
                    raise
            except Exception as e:  # connection reset, timeout...
                last = CodexError(f'Codex request failed: {type(e).__name__}')
            else:
                msgs = [it for it in res.get('output', []) if it.get('type') == 'message' and it.get('role') == 'assistant']
                text = ''.join(p.get('text', '') for it in msgs for p in it.get('content', []) if p.get('type') == 'output_text')
                return text
            LOGGER.warning(f'Codex request failed (attempt {attempt + 1}/{self.max_retries}): {last}')
            time.sleep(min(8, 2 ** attempt))
        raise last or CodexError('Codex request failed.')


def request_image(model: str, prompt: str, image_png: bytes, mask_png: Optional[bytes] = None,
                  timeout: float = 300, stop_event=None) -> bytes:
    """One image edit on the Codex backend (``/images/edits``); returns PNG/JPEG bytes. The
    mask is sent as a second reference image and described in the prompt (BT)."""
    import requests
    refs = [{'image_url': 'data:image/png;base64,' + base64.b64encode(b).decode('ascii')}
            for b in (image_png, mask_png) if b]
    body = {'model': model, 'prompt': prompt, 'n': 1, 'background': 'auto', 'quality': 'auto', 'size': 'auto',
            'images': refs}
    refresh = False
    for _ in range(2):
        if stop_event is not None and stop_event.is_set():
            raise CodexError('stopped')
        tok = account.tokens(force_refresh=refresh)
        r = requests.post(API_URL + '/images/edits', headers=_headers(tok), json=body, timeout=timeout)
        if r.status_code == 401 and not refresh:
            refresh = True
            continue
        if r.status_code == 401:
            raise CodexSignInRequired()
        if not r.ok:
            raise CodexError(f'Codex image HTTP {r.status_code}')
        data = (r.json() or {}).get('data') or []
        enc = data[0].get('b64_json') if data and isinstance(data[0], dict) else None
        if not enc:
            raise CodexError('Codex returned no image.')
        return base64.b64decode(enc)
    raise CodexSignInRequired()
