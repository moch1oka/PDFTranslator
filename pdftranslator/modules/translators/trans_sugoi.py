"""Sugoi offline Japanese -> English (port of BT ``trans_sugoi.py``, CTranslate2). The model
is not downloadable automatically (BT neither): put the Sugoi CTranslate2 model and
``spm.ja.nopretok.model`` in ``data/models/sugoi_translator``."""
import os.path as osp
from typing import List

from pdftranslator.utils.shared import PROGRAM_PATH

from ..base import DEVICE_SELECTOR
from .base import BaseTranslator, ProviderError, register_translator

SUGOI_DIR = osp.join(PROGRAM_PATH, 'data', 'models', 'sugoi_translator')


@register_translator('sugoi')
class SugoiTranslator(BaseTranslator):
    dependencies = ['ctranslate2', 'sentencepiece']
    params = {'device': DEVICE_SELECTOR(), 'description': 'Sugoi offline ja->en (CTranslate2 model in data/models/sugoi_translator).'}
    _load_model_keys = {'translator'}

    def __init__(self, *a, **k):
        self.translator = None
        self.tokenizer = None
        super().__init__(*a, **k)

    def _setup_translator(self):
        self.lang_map.update({'日本語': 'ja', 'English': 'en'})

    def _load_model(self):
        import ctranslate2
        import sentencepiece as spm
        spm_path = osp.join(SUGOI_DIR, 'spm.ja.nopretok.model')
        if not osp.isfile(spm_path):
            raise ProviderError(f'Sugoi model missing: put the CTranslate2 model and spm.ja.nopretok.model in {SUGOI_DIR}')
        dev = self.get_param_value('device')
        self.translator = ctranslate2.Translator(SUGOI_DIR, device='cuda' if dev.startswith('cuda') else 'cpu')
        self.tokenizer = spm.SentencePieceProcessor(model_file=spm_path)

    def _translate(self, src_list: List[str]) -> List[str]:
        if self.translator is None:
            self.load_model()
        text = [s.replace('.', '@').replace('．', '@') for s in src_list]
        tok = self.tokenizer.encode(text, out_type=str, enable_sampling=True, alpha=0.1, nbest_size=-1)
        res = self.translator.translate_batch(tok)
        return [''.join(r[0]['tokens']).replace('▁', ' ').replace('@', '.').strip() for r in res]

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)
        if param_key == 'device':
            self.translator = None

    @property
    def supported_src_list(self) -> List[str]:
        return ['日本語']

    @property
    def supported_tgt_list(self) -> List[str]:
        return ['English']
