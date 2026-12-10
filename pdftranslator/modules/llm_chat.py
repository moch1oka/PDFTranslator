"""Minimal OpenAI-compatible chat client (role of BT ``LLMChatRequester``), plus helpers
ported from BT: image parts (data-URL) and tolerant JSON extraction (strip code fences,
cut the outermost ``{...}``/``[...]``). Adds a PDF ``file`` part (design doc 02 §12).
"""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import requests

from .base import LOGGER



def _error_text(r) -> str:
    """Short reason from an error response: the API's message, not a whole HTML page.

    >>> class R:
    ...     headers = {'content-type': 'text/html'}; text = '<html><body>x</body></html>'
    >>> _error_text(R())
    'an HTML page, not an API answer'
    >>> R.headers = {'content-type': 'application/json'}; R.text = '{}'
    >>> R.json = lambda self: {'error': {'message': 'bad model'}}
    >>> _error_text(R())
    'bad model'
    """
    ctype = str((getattr(r, 'headers', None) or {}).get('content-type') or '').lower()
    text = str(getattr(r, 'text', '') or '').strip()
    if 'html' in ctype or text[:20].lower().lstrip().startswith(('<html', '<!doctype')):
        return 'an HTML page, not an API answer'
    try:
        j = r.json()
        err = j.get('error') if isinstance(j, dict) else None
        msg = err.get('message') if isinstance(err, dict) else err if isinstance(err, str) else None
        if msg:
            return str(msg)[:300]
    except Exception:
        pass
    return text[:300]

class LLMError(RuntimeError):
    pass


def image_part(img: np.ndarray, max_side: int = 1600, quality: int = 90) -> Dict:
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        f = max_side / max(h, w)
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise LLMError('cannot encode image')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()}}


def pdf_part(pdf_bytes: bytes, filename: str = 'document.pdf') -> Dict:
    return {'type': 'file', 'file': {'filename': filename,
                                     'file_data': 'data:application/pdf;base64,' + base64.b64encode(pdf_bytes).decode()}}


def text_part(text: str) -> Dict:
    return {'type': 'text', 'text': text}


def extract_json(text: str) -> Any:
    """Parse the JSON payload of an LLM reply.

    >>> extract_json('Sure:\\n```json\\n{"a": 1}\\n```')
    {'a': 1}
    >>> extract_json('noise [1, 2] tail')
    [1, 2]
    """
    t = (text or '').strip()
    m = re.search(r'```(?:json)?\s*(.*?)```', t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    for open_c, close_c in (('{', '}'), ('[', ']')):
        i, j = t.find(open_c), t.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except Exception:
                continue
    raise LLMError('LLM reply contains no valid JSON')


class LLMClient:
    def __init__(self, api_url: str, api_key: str = '', model: str = '', timeout: float = 180,
                 max_retries: int = 3, temperature: Optional[float] = 0.2, proxy: str = ''):
        self.api_url = (api_url or '').rstrip('/')
        self.api_key = api_key or ''
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.temperature = temperature
        proxy = (proxy or '').strip()
        self.proxies = {'http': proxy, 'https': proxy} if proxy else None

    def _endpoint(self) -> str:
        u = self.api_url
        if u.endswith('/chat/completions'):
            return u
        return u + '/chat/completions'

    def chat(self, messages: List[Dict], json_mode: bool = False, stop_event=None,
             max_tokens: Optional[int] = None, response_format: Optional[Dict] = None,
             extra: Optional[Dict] = None, query: Optional[Dict] = None) -> str:
        """One chat completion. ``response_format`` overrides ``json_mode``'s
        ``{"type": "json_object"}`` (e.g. a ``json_schema``); ``extra`` adds body fields
        (top_p, penalties, seed...), ``query`` URL parameters (openai ``extra_query``). A 400
        answer to a ``response_format`` is retried without it (providers without JSON mode)."""
        if not self.api_url:
            raise LLMError('LLM api_url is empty.')
        if not self.model:
            raise LLMError('LLM model is empty.')
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        body: Dict[str, Any] = {'model': self.model, 'messages': messages}
        if self.temperature is not None:
            body['temperature'] = self.temperature
        if response_format:
            body['response_format'] = response_format
        elif json_mode:
            body['response_format'] = {'type': 'json_object'}
        if max_tokens:
            body['max_tokens'] = max_tokens
        body.update(extra or {})
        last_err = None
        attempt = 0
        while attempt < self.max_retries:
            if stop_event is not None and stop_event.is_set():
                raise LLMError('stopped')
            try:
                r = requests.post(self._endpoint(), headers=headers, json=body, timeout=self.timeout,
                                  params=query or None, proxies=self.proxies)
                if r.status_code in (401, 403):
                    raise LLMError(f'LLM auth failed ({r.status_code}): check api_key.')
                if r.status_code == 400 and 'response_format' in body:
                    body.pop('response_format')  # provider without JSON mode / schemas: not an attempt
                    continue
                if r.status_code >= 400:
                    raise LLMError(f'LLM HTTP {r.status_code} from {self._endpoint()}: {_error_text(r)}')
                try:
                    data = r.json()
                except ValueError:
                    raise LLMError(f'{self._endpoint()} did not answer JSON ({_error_text(r)}): is it an OpenAI-compatible API?')
                return data['choices'][0]['message']['content'] or ''
            except LLMError as e:
                if 'auth failed' in str(e):
                    raise
                last_err = e
            except Exception as e:
                last_err = e
            attempt += 1
            LOGGER.warning(f'LLM request failed (attempt {attempt}/{self.max_retries}): {last_err}')
            if attempt < self.max_retries:
                time.sleep(min(8, 2 ** (attempt - 1)))
        raise LLMError(f'LLM request failed: {last_err}')


LLM_PARAMS = {
    'api_url': {'type': 'editor', 'value': 'https://api.openai.com/v1', 'display_name': 'API URL (OpenAI-compatible)'},
    'api_key': {'type': 'secret', 'value': '', 'display_name': 'API key'},
    'model': {'type': 'editor', 'value': '', 'display_name': 'Model'},
}


def make_client(provider: str, model: str = '', api_url: str = '', api_key: str = '', kind: str = 'text',
                timeout: float = 180, max_retries: int = 3, temperature: Optional[float] = 0.2, proxy: str = ''):
    """Client for a module's provider choice (utils/llm_profiles.py): ``Custom`` uses the
    module's own ``api_url`` / ``api_key``; a named provider its shared profile; ``Codex``
    the ChatGPT sign-in. An empty ``model`` falls back to the provider's default.

    >>> c = make_client('Custom', 'm', 'http://x/v1', 'k'); (type(c).__name__, c.api_url, c.model)
    ('LLMClient', 'http://x/v1', 'm')
    >>> c = make_client('Ollama'); (c.api_url, c.model)
    ('http://localhost:11434/v1', 'qwen2.5')
    """
    from pdftranslator.utils.llm_profiles import CODEX, CUSTOM, PROVIDER_DEFAULTS, models_for, profile
    provider = provider or CUSTOM
    if provider != CUSTOM and provider in PROVIDER_DEFAULTS:
        p = profile(provider)
        if not model:
            opts = models_for(provider, kind)
            model = (p['image_model'] if kind == 'image' else p['model']) or (opts[0] if opts else '')
        if provider == CODEX:
            from .codex import CodexClient
            return CodexClient(model, timeout=max(timeout, 300), max_retries=max_retries, proxy=proxy)
        api_url, api_key = p['base_url'], p['api_key']
    return LLMClient(api_url, api_key, model, timeout=timeout, max_retries=max_retries,
                     temperature=temperature, proxy=proxy)


PROVIDER_PARAM_DOC = ('Custom: the API URL / key below. Other providers use the key and URL set once in '
                      'Settings > LLM providers (Codex: ChatGPT sign-in).')
