"""Sakura LLM, Japanese -> Simplified Chinese (slim port of BT ``trans_sakura.py``).

Talks to a local Sakura server (llama.cpp / vLLM, OpenAI-compatible) with the system prompts
of Sakura 0.9 / 1.0 / GalTransl v1 and an optional glossary. Lines are wrapped in 「」 like BT;
when the reply has the wrong number of lines or degenerates into repeats, it is retried with
stricter sampling and finally translated line by line.

Glossary file (``dict path``): JSON ``[{"src": "...", "dst": "...", "info": "..."}]`` or
``{"src": "dst"}``, or text lines ``src->dst #note`` / ``src dst note`` (GalTransl).

>>> SakuraTranslator._parse_dict_lines(['魔法->魔法 #magic', '// c', 'アリス	爱丽丝	girl'])
[('魔法', '魔法', 'magic'), ('アリス', '爱丽丝', 'girl')]
>>> SakuraTranslator._repeats('あああああああああああああああああああああああああ', 20)
True
"""
import json
import os
import re
from typing import List, Tuple

from pdftranslator.modules.llm_chat import LLMClient, LLMError

from .base import BaseTranslator, ProviderError, register_translator

SYS_09 = ('你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，'
          '并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。')
SYS_GAL = ('你是一个视觉小说翻译模型，可以通顺地使用给定的术语表以指定的风格将日文翻译成简体中文，并联系上下文正确使用人称代词，'
           '注意不要混淆使役态和被动态的主语和宾语，不要擅自添加原文中没有的代词，也不要擅自增加或减少换行。')
STYLES = [(0.1, 0.3, 0.0), (0.1, 0.3, 0.05), (0.3, 0.3, 0.1), (0.3, 0.3, 0.2)]  # temperature, top_p, freq penalty
EMOJI = re.compile('[\U0001F300-\U0001FAFF☀-➿]')


@register_translator('sakura')
class SakuraTranslator(BaseTranslator):
    params = {
        'api baseurl': {'type': 'editor', 'value': 'http://127.0.0.1:8080/v1', 'display_name': 'API base URL'},
        'version': {'type': 'selector', 'options': ['0.9', '1.0', 'galtransl-v1'], 'value': '1.0',
                    'display_name': 'Model version'},
        'dict path': {'type': 'editor', 'value': '', 'display_name': 'Glossary file'},
        'force apply dict': {'type': 'checkbox', 'value': False, 'display_name': 'Send the whole glossary',
                             'description': 'Send every glossary entry, not only those found in the text.'},
        'retry attempts': {'value': 3, 'display_name': 'Retry attempts'},
        'timeout': {'value': 999, 'display_name': 'Timeout (s)'},
        'max tokens': {'value': 1024, 'display_name': 'Max tokens'},
        'repeat detect threshold': {'value': 20, 'display_name': 'Repeat detect threshold'},
        'delay': 0.0,
        'description': 'Sakura local LLM (ja -> zh), OpenAI-compatible server.',
    }

    def _setup_translator(self):
        self.lang_map.update({'日本語': 'ja', '简体中文': 'zh'})
        self._dict_cache = (None, [])

    @property
    def supported_src_list(self) -> List[str]:
        return ['日本語']

    @property
    def supported_tgt_list(self) -> List[str]:
        return ['简体中文']

    # ---- glossary ---------------------------------------------------------------------
    @staticmethod
    def _parse_dict_lines(lines) -> List[Tuple[str, str, str]]:
        out = []
        for ln in lines:
            ln = ln.strip()
            if not ln or ln.startswith(('//', '#')):
                continue
            if '->' in ln:
                src, rest = ln.split('->', 1)
                dst, _, info = rest.partition('#')
            else:
                parts = re.split(r'\t+| {2,}|\t', ln)
                if len(parts) < 2:
                    parts = ln.split(None, 2)
                if len(parts) < 2:
                    continue
                src, dst, info = parts[0], parts[1], (parts[2] if len(parts) > 2 else '')
            out.append((src.strip(), dst.strip(), info.strip()))
        return out

    def _entries(self) -> List[Tuple[str, str, str]]:
        path = str(self.get_param_value('dict path') or '').strip()
        if not path or not os.path.isfile(path):
            return []
        key = (path, os.path.getmtime(path))
        if self._dict_cache[0] == key:
            return self._dict_cache[1]
        with open(path, 'r', encoding='utf8') as f:
            raw = f.read()
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                ent = [(k, str(v), '') for k, v in data.items()]
            else:
                ent = [(d.get('src', ''), d.get('dst', ''), d.get('info', '')) for d in data if isinstance(d, dict)]
        except ValueError:
            ent = self._parse_dict_lines(raw.splitlines())
        self._dict_cache = (key, ent)
        return ent

    def _dict_text(self, text: str) -> str:
        force = bool(self.get_param_value('force apply dict'))
        rows = []
        for src, dst, info in self._entries():
            if src and (force or src in text):
                rows.append(f'{src}->{dst}' + (f' #{info}' if info else ''))
        return '\n'.join(rows)

    # ---- requests ---------------------------------------------------------------------
    @staticmethod
    def _repeats(s: str, threshold: int = 20) -> bool:
        if len(s) < threshold:
            return False
        return bool(re.search(r'(.{1,8}?)\1{%d,}' % max(2, threshold // 2), s)) or bool(
            re.search(r'(.)\1{%d,}' % (threshold - 1), s))

    def _messages(self, raw: str):
        ver = self.get_param_value('version')
        gl = self._dict_text(raw)
        if ver == '0.9' or (ver == '1.0' and not gl):
            return [{'role': 'system', 'content': SYS_09}, {'role': 'user', 'content': f'将下面的日文文本翻译成中文：{raw}'}]
        if ver == '1.0':
            return [{'role': 'system', 'content': SYS_09},
                    {'role': 'user', 'content': f'根据以下术语表（可以为空）：\n{gl}\n将下面的日文文本根据对应关系和备注翻译成中文：{raw}'}]
        return [{'role': 'system', 'content': SYS_GAL},
                {'role': 'user', 'content': f'根据以下术语表：\n{gl}\n将下面的日文文本根据上述术语表的对应关系和注释翻译成中文：{raw}'}]

    def _ask(self, lines: List[str], style: int = 0) -> str:
        t, p, fp = STYLES[min(style, len(STYLES) - 1)]
        client = LLMClient(str(self.get_param_value('api baseurl')).strip(), 'sk-sakura', 'sukinishiro',
                           timeout=float(self.get_param_value('timeout') or 999), max_retries=1, temperature=t)
        try:
            return client.chat(self._messages('\n'.join(lines)), max_tokens=int(self.get_param_value('max tokens') or 1024),
                               extra={'top_p': p, 'frequency_penalty': fp},
                               stop_event=getattr(self, '_stop_event', None)) or ''
        except LLMError as e:
            raise ProviderError(f'Sakura: {e} (is the Sakura server running at {self.get_param_value("api baseurl")}?)') from e

    def _translate(self, src_list: List[str]) -> List[str]:
        queries = ['「' + EMOJI.sub('', s).replace('❤', '♥') + '」' for s in src_list]
        thr = int(self.get_param_value('repeat detect threshold') or 20)
        tries = max(1, int(self.get_param_value('retry attempts') or 1))
        for k in range(tries + 1):
            resp = self._ask(queries, k)
            rows = resp.split('\n')
            if len(rows) == len(queries) and not self._repeats(resp, thr):
                return [r.strip().strip('「」') for r in rows]
            self.logger.warning(f'Sakura: {len(rows)} lines for {len(queries)} (or repeats), retry {k + 1}.')
        out = []
        for q in queries:  # BT: last resort, one line at a time
            r = self._ask([q], 0)
            out.append(q.strip('「」') if self._repeats(r, thr) else r.strip().strip('「」'))
        return out
