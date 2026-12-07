"""M2M100 1.2B offline translator via CTranslate2 (port of BT ``trans_m2m100.py``).

Needs ``ctranslate2``, ``sentencepiece`` and ``transformers``; the model (~2.5 GB) is
downloaded to ``data/models/m2m100-1.2B-ctranslate2`` on first use (sha256-checked) or can be
put there by hand. Changes vs BT: languages use the program's display names (BT used English
names, so 'Tiếng Việt' never matched), the model loads on first use, the language token comes
from ``get_lang_token`` (``lang_code_to_token`` is gone in recent transformers), and the
CPU runs the model in int8 (BT: CTranslate2 default type, float32 for these weights).
"""
import os.path as osp
from typing import List

from .base import BaseTranslator, register_translator
from ..base import DEVICE_SELECTOR, require_packages  # noqa: F401

CT_MODEL_PATH = 'data/models/m2m100-1.2B-ctranslate2'
_HF = 'https://huggingface.co/entai2965/m2m100-1.2B-ctranslate2/resolve/main/'


@register_translator('m2m100')
class M2M100Translator(BaseTranslator):
    dependencies = ['ctranslate2', 'sentencepiece', 'transformers']
    _load_model_keys = {'translator', 'tokenizer'}
    max_chars_per_request = 2000
    params = {
        'device': DEVICE_SELECTOR(),
        'description': 'M2M100 1.2B (offline, 100 languages; ~2.5 GB model downloaded on first use).',
    }
    download_file_list = [
        {'url': _HF + 'config.json', 'files': CT_MODEL_PATH + '/config.json'},
        {'url': _HF + 'model.bin', 'files': CT_MODEL_PATH + '/model.bin',
         'sha256_pre_calculated': '1d5ddc1a1049de15acba4f985e23b64d3795b3c435e9b2f80031df93cb893aa5'},
        {'url': _HF + 'sentencepiece.bpe.model', 'files': CT_MODEL_PATH + '/sentencepiece.bpe.model',
         'sha256_pre_calculated': 'd8f7c76ed2a5e0822be39f0a4f95a55eb19c78f4593ce609e2edbc2aea4d380a'},
        {'url': _HF + 'shared_vocabulary.json', 'files': CT_MODEL_PATH + '/shared_vocabulary.json'},
        {'url': _HF + 'vocab.json', 'files': CT_MODEL_PATH + '/vocab.json'},
    ]

    def _setup_translator(self):
        self.lang_map.update({
            'English': 'en', 'Tiếng Việt': 'vi', '日本語': 'ja', '简体中文': 'zh', '繁體中文': 'zh', '한국어': 'ko',
            'Français': 'fr', 'Deutsch': 'de', 'Español': 'es', 'русский язык': 'ru', 'čeština': 'cs',
            'Nederlands': 'nl', 'magyar nyelv': 'hu', 'Italiano': 'it', 'Polski': 'pl', 'Português': 'pt',
            'Brazilian Portuguese': 'pt', 'limba română': 'ro', 'Türk dili': 'tr', 'украї́нська мо́ва': 'uk',
            'Thai': 'th', 'Arabic': 'ar', 'Hindi': 'hi', 'Malayalam': 'ml', 'Tamil': 'ta'})
        self.translator = None
        self.tokenizer = None
        self._device = None

    def _load_model(self):
        require_packages('m2m100', ['ctranslate2', 'sentencepiece', 'transformers'])
        from pdftranslator.utils.model_download import ensure_files
        paths = ensure_files(self.download_file_list)
        model_dir = osp.dirname(paths[0])
        import ctranslate2
        import transformers
        device = self.get_param_value('device')
        if self.translator is None or self._device != device:
            # the weights are float32 (~5 GB in RAM); int8 on CPU needs ~1.3 GB and is faster
            compute_type = 'int8' if device == 'cpu' else 'auto'
            self.translator = ctranslate2.Translator(model_dir, device=device, compute_type=compute_type)
            self._device = device
        if self.tokenizer is None:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, clean_up_tokenization_spaces=True)

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)
        if param_key == 'device':
            self.translator = None  # CTranslate2 binds its device: rebuilt on the next run

    def _lang_token(self, code: str) -> str:
        get = getattr(self.tokenizer, 'get_lang_token', None)
        return get(code) if get else f'__{code}__'

    def _translate(self, src_list: List[str]) -> List[str]:
        self.tokenizer.src_lang = self.lang_map[self.lang_source]
        tokens = [self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(s)) for s in src_list]
        prefix = [self._lang_token(self.lang_map[self.lang_target])]
        results = self.translator.translate_batch(tokens, target_prefix=[prefix] * len(src_list))
        return [self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(r.hypotheses[0][1:])) for r in results]
