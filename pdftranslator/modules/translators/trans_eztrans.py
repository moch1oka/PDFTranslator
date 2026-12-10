"""ezTrans XP (J<->K, Windows only; port of BT ``trans_eztrans.py``). The 32-bit engine DLL
is driven through ``msl-loadlib``'s 32-bit server (``module_eztrans32.py``)."""
import os
from typing import List, Union

from .base import BaseTranslator, ProviderError, register_translator


def fullwidth_to_halfwidth(text: Union[str, List[str]]):
    """
    >>> fullwidth_to_halfwidth('ＡＢ　１')
    'AB 1'
    """
    mapping = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}
    mapping[0x3000] = 0x0020
    if isinstance(text, list):
        return [t.translate(mapping) for t in text]
    return text.translate(mapping)


@register_translator('eztrans')
class EzTransTranslator(BaseTranslator):
    dependencies = ['msl-loadlib']
    params = {
        'path_dat': {'type': 'editor', 'value': 'C:\\Program Files (x86)\\ChangShinSoft\\ezTrans XP\\Dat',
                     'display_name': 'DAT Path'},
        'path_j2k': {'type': 'editor', 'value': 'C:\\Program Files (x86)\\ChangShinSoft\\ezTrans XP\\J2KEngine.dll',
                     'display_name': 'J2KEngine.dll Path'},
        'path_k2j': {'type': 'editor', 'value': 'C:\\Program Files (x86)\\ChangShinSoft\\ezTrans XP\\ehnd-kor.dll',
                     'display_name': 'ehnd-kor.dll Path (optional)'},
        'description': 'ezTrans XP offline Japanese <-> Korean (Windows, ezTrans installed).',
    }

    def __init__(self, *a, **k):
        self._engines = {}
        super().__init__(*a, **k)

    def _setup_translator(self):
        self.lang_map.update({'日本語': 'j', '한국어': 'k'})

    def _engine(self, kind: str):
        if kind in self._engines:
            return self._engines[kind]
        if os.name != 'nt':
            raise ProviderError('ezTrans only runs on Windows.')
        path = self.get_param_value('path_j2k' if kind == 'J2K' else 'path_k2j')
        if not os.path.exists(path):
            raise ProviderError(f'ezTrans engine not found: {path}')
        from msl.loadlib import Client64

        class _Client(Client64):
            def __init__(self, engine_path, engine_type, dat_path):
                super().__init__(module32=os.path.join(os.path.dirname(os.path.realpath(__file__)), 'module_eztrans32.py'),
                                 engine_path=engine_path, engine_type=engine_type, dat_path=dat_path)

            def translate(self, src):
                return self.request32('translate', src)

        self._engines[kind] = _Client(path, kind, self.get_param_value('path_dat'))
        return self._engines[kind]

    def _translate(self, src_list: List[str]) -> List[str]:
        s, t = self.lang_map[self.lang_source], self.lang_map[self.lang_target]
        if s == t:
            return list(src_list)
        out = self._engine(f'{s.upper()}2{t.upper()}').translate(src_list)
        return fullwidth_to_halfwidth(out) if s == 'k' else out

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)
        self._engines.clear()

    @property
    def supported_src_list(self) -> List[str]:
        return ['日本語', '한국어']

    @property
    def supported_tgt_list(self) -> List[str]:
        return ['한국어', '日本語']
