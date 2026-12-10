"""Inpaint with an image-capable LLM (BT ``inpaint_llm.py``, simplified): the crop around
each text block (or the whole image) is sent with its mask and a cleanup prompt; only the
masked pixels of the answer are kept (the base class pastes them back, matches the fill
tone and flattens flat backgrounds), so the rest of the artwork is untouched even when the
model redraws it slightly.

Transports by provider:
- OpenAI / Custom / others with an OpenAI ``/images/edits`` endpoint: multipart image +
  mask (transparent = to repaint);
- OpenRouter, Gemini: chat completion with image output (``modalities: image``);
- Codex: the ChatGPT plan's image edit (``modules/codex.py``).
"""
from __future__ import annotations

import base64
import time
from typing import List, Optional

import cv2
import numpy as np

from .base import InpainterBase, register_inpainter
from ..exceptions import LLMUserActionRequiredError, ModuleRunError

PROMPT = ('Remove all text inside the masked area of this image (letters, numbers, labels, captions) and '
          'fill it with the background that would be behind it, continuing lines, textures and colours of '
          'the surroundings. Keep everything outside the mask exactly as it is. Do not add any text.')
MASK_NOTE = ' The second image is the mask: white marks the area to clean.'


def _png(img: np.ndarray) -> bytes:
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode('.png', img)
    if not ok:
        raise RuntimeError('cannot encode image')
    return buf.tobytes()


def _decode(data: bytes, size) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise RuntimeError('the provider returned an unreadable image')
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    w, h = size
    if arr.shape[1] != w or arr.shape[0] != h:
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return arr


@register_inpainter('llm_inpaint')
class LLMInpaint(InpainterBase):
    inpaint_by_block = True
    params = {
        'provider': {'type': 'selector', 'value': 'OpenAI', 'display_name': 'Provider',
                     'options': ['Custom', 'OpenAI', 'Gemini', 'OpenRouter', 'Codex'],
                     'description': 'Custom: the API URL / key below. Other providers use the key set once in '
                                    'Settings > LLM providers (Codex: ChatGPT sign-in).'},
        'model': {'type': 'editor', 'value': '', 'display_name': 'Image model (empty = provider default)'},
        'api_url': {'type': 'editor', 'value': 'https://api.openai.com/v1', 'display_name': 'API URL (Custom)'},
        'api_key': {'type': 'secret', 'value': '', 'display_name': 'API key (Custom)'},
        'transport': {'type': 'selector', 'options': ['auto', 'images/edits', 'chat'], 'value': 'auto',
                      'display_name': 'Request type',
                      'description': 'auto: chat with image output for OpenRouter / Gemini, images/edits otherwise.'},
        'prompt': {'type': 'editor', 'value': '', 'display_name': 'Extra prompt'},
        'inpaint by block': {'type': 'checkbox', 'value': True, 'display_name': 'Inpaint by block',
                             'description': 'Send the area around each text block instead of the whole image.'},
        'max resolution': {'type': 'selector', 'options': [0, 512, 768, 1024, 1280], 'value': 1024,
                           'display_name': 'Max resolution (0 = original)'},
        'retry attempts': {'value': 3, 'display_name': 'Retry attempts'},
        'delay': {'value': 0.5, 'display_name': 'Delay between requests (s)'},
        'timeout': {'value': 300, 'display_name': 'Request timeout (s)'},
        'description': 'Remove text with an image-editing LLM (gpt-image, Gemini image, Codex...).',
    }

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.inpaint_by_block = bool(self.get_param_value('inpaint by block'))

    def updateParam(self, param_key: str, param_content) -> None:
        super().updateParam(param_key, param_content)
        if param_key == 'inpaint by block':
            self.inpaint_by_block = bool(self.get_param_value('inpaint by block'))

    # ---- settings ---------------------------------------------------------------------
    def _target(self):
        from pdftranslator.utils.llm_profiles import CUSTOM, models_for, profile
        prov = self.get_param_value('provider') or CUSTOM
        model = str(self.get_param_value('model') or '').strip()
        if prov == CUSTOM:
            return prov, self.get_param_value('api_url'), self.get_param_value('api_key'), model
        p = profile(prov)
        if not model:
            opts = models_for(prov, 'image')
            model = p['image_model'] or (opts[0] if opts else '')
        return prov, p.get('image_base_url') or p['base_url'], p['api_key'], model

    def _prompt(self) -> str:
        extra = str(self.get_param_value('prompt') or '').strip()
        return PROMPT + (' ' + extra if extra else '')

    # ---- requests -----------------------------------------------------------------------
    def _edits(self, url: str, key: str, model: str, img: np.ndarray, mask: np.ndarray, timeout: float) -> bytes:
        import requests
        rgba = np.dstack([img, np.where(mask > 0, 0, 255).astype(np.uint8)])  # transparent = repaint
        files = {'image': ('image.png', _png(img), 'image/png'), 'mask': ('mask.png', _png(rgba), 'image/png')}
        data = {'model': model, 'prompt': self._prompt(), 'n': '1'}
        r = requests.post(url.rstrip('/') + '/images/edits', headers={'Authorization': f'Bearer {key}'} if key else {},
                          files=files, data=data, timeout=timeout)
        if r.status_code in (401, 403):
            raise RuntimeError(f'auth failed ({r.status_code}): check the API key')
        if not r.ok:
            raise RuntimeError(f'HTTP {r.status_code}: {r.text[:200]}')
        item = (r.json().get('data') or [{}])[0]
        if item.get('b64_json'):
            return base64.b64decode(item['b64_json'])
        if item.get('url'):
            return requests.get(item['url'], timeout=timeout).content
        raise RuntimeError('no image in the answer')

    def _chat(self, url: str, key: str, model: str, img: np.ndarray, mask: np.ndarray, timeout: float) -> bytes:
        import requests
        parts = [{'type': 'text', 'text': self._prompt() + MASK_NOTE}]
        for a in (img, np.dstack([mask] * 3)):
            parts.append({'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + base64.b64encode(_png(a)).decode('ascii')}})
        body = {'model': model, 'messages': [{'role': 'user', 'content': parts}], 'modalities': ['image', 'text']}
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = f'Bearer {key}'
        r = requests.post(url.rstrip('/') + '/chat/completions', headers=headers, json=body, timeout=timeout)
        if r.status_code in (401, 403):
            raise RuntimeError(f'auth failed ({r.status_code}): check the API key')
        if not r.ok:
            raise RuntimeError(f'HTTP {r.status_code}: {r.text[:200]}')
        msg = (r.json().get('choices') or [{}])[0].get('message') or {}
        cands = list(msg.get('images') or [])
        content = msg.get('content')
        if isinstance(content, list):
            cands += [p for p in content if isinstance(p, dict) and p.get('type') in ('image_url', 'output_image')]
        for c in cands:
            u = (c.get('image_url') or {}).get('url') if isinstance(c.get('image_url'), dict) else c.get('image_url')
            if isinstance(u, str) and u.startswith('data:') and ',' in u:
                return base64.b64decode(u.split(',', 1)[1])
        raise RuntimeError('the model answered without an image (is it an image model?)')

    def _request(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        prov, url, key, model = self._target()
        if not model:
            raise ModuleRunError(f'{self.name}: image model is empty (inpainter settings)')
        h, w = img.shape[:2]
        limit = int(self.get_param_value('max resolution') or 0)
        s = limit / max(h, w) if limit and max(h, w) > limit else 1.0
        im, mk = img, mask
        if s < 1.0:
            size = (max(1, int(w * s)), max(1, int(h * s)))
            im = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        timeout = float(self.get_param_value('timeout') or 300)
        stop = getattr(self, '_stop_event', None)
        if prov == 'Codex':
            from pdftranslator.modules.codex import request_image
            data = request_image(model, self._prompt() + MASK_NOTE, _png(im), _png(mk), timeout=timeout, stop_event=stop)
        else:
            tr = self.get_param_value('transport')
            if tr == 'auto':
                tr = 'chat' if prov in ('OpenRouter', 'Gemini') else 'images/edits'
            fn = self._chat if tr == 'chat' else self._edits
            data = fn(url, key, model, im, mk, timeout)
        return _decode(data, (w, h))

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, rects: Optional[List[List[int]]] = None) -> np.ndarray:
        if not (mask > 0).any():
            return img.copy()
        tries = max(1, int(self.get_param_value('retry attempts') or 1))
        err = None
        for k in range(tries):
            if self.stop_requested():
                raise RuntimeError('stopped')
            try:
                out = self._request(img, mask)
                time.sleep(max(0.0, float(self.get_param_value('delay') or 0)))
                return out
            except (ModuleRunError, LLMUserActionRequiredError):
                raise   # settings / sign-in problem: retrying cannot help
            except Exception as e:
                err = e
                if 'auth failed' in str(e) or 'Sign in' in str(e):
                    break
                self.logger.warning(f'LLM inpaint failed ({e}); attempt {k + 1}/{tries}.')
                time.sleep(2 * (k + 1))
        raise RuntimeError(f'LLM inpaint failed: {err}')
