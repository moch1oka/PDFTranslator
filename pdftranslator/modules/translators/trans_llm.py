"""LLM translator over an OpenAI-compatible chat API (port of BT ``trans_llm.py``).

Kept from BT: the JSON id contract (``llm_contract.py``), glossary files (matching / all),
history of earlier requests of the run within a token budget, page image (vision),
response format json_object / json_schema, penalties, retries with a pause, max requests per
minute, delay between requests, proxy, and context-length recovery (drop the oldest history
first, without using a retry).
Providers (OpenAI, Gemini, OpenRouter, DeepSeek, LM Studio, Ollama, Codex with the ChatGPT sign-in)
come from Settings > LLM providers; Custom keeps the URL / key of this module.
Not ported: page
summaries / compacted memory and explicit prompt-cache markers; token counts are estimated
from the text size (BT uses tiktoken).
"""
import collections
import re
import threading
import time
from typing import Deque, List, Optional, Tuple

from pdftranslator.modules.codex import CodexError
from pdftranslator.modules.llm_chat import LLMError, image_part, make_client

from .base import LOGGER, BaseTranslator, ProviderError, register_translator
from .glossary import load_glossary
from .llm_contract import (HistoryPage, assemble_translation_request, history_tokens, parse_translation_response,
                           translation_json_schema, translation_system_prompt)

MAX_PAGE_LONG_SIDE = 1536  # BT
PAGE_IMAGE_JPEG_QUALITY = 85  # BT

_RATE_LOCK = threading.Lock()
_RATE_TIMES: Deque[float] = collections.deque()


def wait_rate_limit(max_per_minute: int, now=time.monotonic, sleep=time.sleep) -> None:
    """Block until one more request fits in the last 60 s (shared by all LLM translators).

    >>> t = [0.0]; slept = []
    >>> _RATE_TIMES.clear()
    >>> for _ in range(3): wait_rate_limit(2, now=lambda: t[0], sleep=slept.append)
    >>> slept
    [60.0]
    """
    if max_per_minute <= 0:
        return
    with _RATE_LOCK:
        t = now()
        while _RATE_TIMES and t - _RATE_TIMES[0] >= 60:
            _RATE_TIMES.popleft()
        while len(_RATE_TIMES) >= max_per_minute:
            sleep(60 - (t - _RATE_TIMES[0]))
            _RATE_TIMES.popleft()  # the oldest request has left the window during the sleep
            t = now()
        _RATE_TIMES.append(t)


def is_context_length_error(e: Exception) -> bool:
    """
    >>> is_context_length_error(LLMError("LLM HTTP 400: This model's maximum context length is 8192 tokens"))
    True
    >>> is_context_length_error(LLMError('LLM HTTP 500: oops'))
    False
    """
    s = str(e).lower()
    return bool(re.search(r'context[ _-]?(length|window)|too many tokens|prompt is too long|reduce the length', s))


_LANG_NAMES = {
    '简体中文': 'Simplified Chinese', '繁體中文': 'Traditional Chinese', '日本語': 'Japanese', 'English': 'English',
    '한국어': 'Korean', 'Tiếng Việt': 'Vietnamese', 'čeština': 'Czech', 'Français': 'French', 'Deutsch': 'German',
    'magyar nyelv': 'Hungarian', 'Italiano': 'Italian', 'Polski': 'Polish', 'Português': 'Portuguese',
    'Brazilian Portuguese': 'Brazilian Portuguese', 'limba română': 'Romanian', 'русский язык': 'Russian',
    'Español': 'Spanish', 'Türk dili': 'Turkish', 'украї́нська мо́ва': 'Ukrainian', 'Thai': 'Thai',
    'Arabic': 'Arabic', 'Malayalam': 'Malayalam', 'Tamil': 'Tamil', 'Hindi': 'Hindi', 'Nederlands': 'Dutch',
}


@register_translator('llm')
class TransLLM(BaseTranslator):
    max_chars_per_request = 3000
    markup_format = 'markdown'
    params = {
        'provider': {'type': 'selector', 'value': 'Custom', 'display_name': 'Provider',
                     'options': ['Custom', 'OpenAI', 'Gemini', 'OpenRouter', 'DeepSeek', 'LM Studio', 'Ollama', 'Codex'],
                     'description': 'Custom: the API URL / key below. Other providers use the key set once in '
                                    'Settings > LLM providers (Codex: ChatGPT sign-in).'},
        'model': {'type': 'editor', 'value': '', 'display_name': 'Model (empty = provider default)'},
        'api_url': {'type': 'editor', 'value': 'https://api.openai.com/v1', 'display_name': 'API URL (Custom)'},
        'api_key': {'type': 'secret', 'value': '', 'display_name': 'API key (Custom)'},
        'temperature': 0.2,
        'max tokens': {'value': 0, 'display_name': 'Max output tokens (0: provider default)'},
        'frequency penalty': {'value': 0.0, 'display_name': 'Frequency penalty'},
        'presence penalty': {'value': 0.0, 'display_name': 'Presence penalty'},
        'response format': {'type': 'selector', 'options': ['json_object', 'json_schema', 'none'],
                            'value': 'json_object', 'display_name': 'Response format'},
        'extra_instructions': {'type': 'editor', 'value': '', 'display_name': 'Extra instructions (style only)'},
        'glossary path': {'value': '', 'display_name': 'Glossary file (.json / .txt / .tsv)'},
        'glossary mode': {'type': 'selector', 'options': ['matching', 'all'], 'value': 'matching',
                          'display_name': 'Glossary mode'},
        'context': {'type': 'selector', 'options': ['page', 'history'], 'value': 'page',
                    'display_name': 'Context',
                    'description': 'history: resend earlier translated pages of this run (more tokens, more consistent terms).'},
        'history token budget': {'value': 10000, 'display_name': 'History token budget'},
        'vision': {'type': 'checkbox', 'value': False, 'display_name': 'Send page image (vision model)'},
        'max requests per minute': {'value': 20, 'display_name': 'Max requests per minute'},
        'delay': {'value': 0.3, 'display_name': 'Delay between requests (s)'},
        'retry attempts': {'value': 5, 'display_name': 'Retry attempts'},
        'retry timeout': {'value': 7.0, 'display_name': 'Pause between retries (s)'},
        'timeout': {'value': 180, 'display_name': 'Request timeout (s)'},
        'proxy': {'value': '', 'display_name': 'Proxy'},
        'description': 'Translate with an OpenAI-compatible LLM (OpenAI, DeepSeek, Gemini, OpenRouter, Ollama, LM Studio...).',
    }

    def _setup_translator(self):
        self.lang_map.update(_LANG_NAMES)
        self._history: List[Tuple[object, int, HistoryPage]] = []  # (project, page, request)
        self._page_image = None  # ((project, page), image part)

    def unload_model(self, empty_cache=False) -> bool:
        self._history.clear()
        self._page_image = None
        return super().unload_model(empty_cache)

    # -- params -------------------------------------------------------------------------------
    def _num(self, key: str, default: float) -> float:
        try:
            return float(self.get_param_value(key))
        except (TypeError, ValueError):
            return default

    def _str(self, key: str) -> str:
        return str(self.get_param_value(key) or '').strip()

    def _client(self):
        t = self.get_param_value('temperature')
        try:
            temperature = None if t in ('', None) else float(t)
        except (TypeError, ValueError):
            temperature = 0.2
        # retries are counted here (API and parse failures share one budget, as in BT)
        return make_client(self._str('provider'), self._str('model'), self._str('api_url'), self._str('api_key'),
                           timeout=self._num('timeout', 180), max_retries=1, temperature=temperature,
                           proxy=self._str('proxy'))

    def _array_response(self) -> bool:
        # BT: GPT models and Codex get arrays
        return self._str('provider') == 'Codex' or bool(re.match(r'(?i)(openai/)?gpt-\d', self._str('model')))

    # -- context ------------------------------------------------------------------------------
    def _history_window(self) -> List[HistoryPage]:
        if self._str('context') != 'history' or not self.page_context:
            return []
        proj, page = self.page_context
        self._history = [h for h in self._history if h[0] is proj]  # another project: start over
        budget = int(self._num('history token budget', 10000))
        out: List[HistoryPage] = []
        used = 0
        for _, p, h in reversed(self._history):
            if p > page:
                continue  # re-translating an earlier page: later pages are not its context
            cost = history_tokens(h)
            if used + cost > budget:
                break
            out.append(h)
            used += cost
        return out[::-1]

    def _remember(self, sources, translations) -> None:
        if self._str('context') != 'history' or not self.page_context:
            return
        proj, page = self.page_context
        self._history = [h for h in self._history if h[0] is proj][-200:]
        self._history.append((proj, page, HistoryPage(tuple(sources), tuple(translations))))

    def _vision_part(self):
        if not self.get_param_value('vision') or not self.page_context:
            return None
        key = self.page_context
        if self._page_image is not None and self._page_image[0][0] is key[0] and self._page_image[0][1] == key[1]:
            return self._page_image[1]
        proj, page = key
        doc = getattr(proj, 'doc', None)
        if doc is None:
            return None
        w, h = doc.page_size(page)
        dpi = min(144.0, MAX_PAGE_LONG_SIDE * 72.0 / max(w, h, 1))
        part = image_part(doc.render_page(page, dpi), max_side=MAX_PAGE_LONG_SIDE, quality=PAGE_IMAGE_JPEG_QUALITY)
        self._page_image = (key, part)
        return part

    # -- request ------------------------------------------------------------------------------
    def _response_format(self, expected: int, array: bool):
        fmt = self._str('response format')
        if fmt == 'none':
            return None
        if fmt == 'json_schema':
            return {'type': 'json_schema', 'json_schema': {
                'name': 'translation_response', 'strict': True,
                'schema': translation_json_schema(expected, array_response=array)}}
        return {'type': 'json_object'}

    def _translate(self, src_list: List[str]) -> List[str]:
        client = self._client()
        if not client.model:
            raise ProviderError('LLM: model is empty (set it in the translator settings).')
        array = self._array_response()
        src_name = _LANG_NAMES.get(self.lang_source, self.lang_source)
        tgt_name = _LANG_NAMES.get(self.lang_target, self.lang_target)
        history = self._history_window()
        glossary = load_glossary(self._str('glossary path')) if self._str('glossary path') else ()
        image = self._vision_part()
        system = translation_system_prompt(self._str('extra_instructions'), tgt_name, history_enabled=bool(history),
                                           array_response=array, vision=image is not None)
        extra = {}
        for key, field in (('frequency penalty', 'frequency_penalty'), ('presence penalty', 'presence_penalty')):
            v = self._num(key, 0.0)
            if v > 0:
                extra[field] = v
        max_tokens = int(self._num('max tokens', 0)) or None
        retries = max(1, int(self._num('retry attempts', 5)))
        attempt = 0
        stop_event = getattr(self, '_stop_event', None)
        while True:
            if self.stop_requested():
                raise ProviderError('stopped')
            messages = assemble_translation_request(
                src_list, system_prompt=system, source_language=src_name, target_language=tgt_name,
                glossary=glossary, glossary_mode=self._str('glossary mode'), history=history,
                array_response=array, image_part=image)
            wait_rate_limit(int(self._num('max requests per minute', 20)))
            try:
                raw = client.chat(messages, stop_event=stop_event, max_tokens=max_tokens,
                                  response_format=self._response_format(len(src_list), array), extra=extra)
                res = list(parse_translation_response(raw, len(src_list), array_response=array))
                self._remember(src_list, res)
                self.wait_delay()
                return res
            except (LLMError, CodexError) as e:
                if 'auth failed' in str(e) or str(e) == 'stopped' or 'Sign in' in str(e) or 'usage limit' in str(e):
                    raise ProviderError(str(e)) from e
                if history and is_context_length_error(e):
                    history = history[1:]  # drop the oldest page; does not use a retry (BT)
                    system = translation_system_prompt(self._str('extra_instructions'), tgt_name,
                                                       history_enabled=bool(history), array_response=array,
                                                       vision=image is not None)
                    LOGGER.warning(f'LLM context too long: {len(history)} history request(s) kept.')
                    continue
                err = e
            except Exception as e:  # bad JSON / wrong ids
                err = e
            attempt += 1
            if attempt >= retries:
                raise ProviderError(f'LLM translation failed after {attempt} attempt(s): {err}') from err
            LOGGER.warning(f'LLM translation failed ({err}); attempt {attempt}/{retries}.')
            time.sleep(max(0.0, self._num('retry timeout', 7.0)))
