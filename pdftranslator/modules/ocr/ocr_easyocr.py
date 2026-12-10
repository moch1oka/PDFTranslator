"""EasyOCR (JaidedAI, PyTorch): CRAFT line detection + recognizer for 80+ languages, Vietnamese
included; as owocr uses it ([language, 'en'] reader). Models go to data/models/easyocr."""
from __future__ import annotations

import os
import os.path as osp

import numpy as np

from pdftranslator.utils.shared import PROGRAM_PATH

from ..exceptions import ModuleRunError
from .base import DEFAULT_DEVICE, DEVICE_SELECTOR, OCRBase, join_rows, quad_box, register_OCR
from .cloud_common import cloud_lang

MODEL_DIR = osp.join(PROGRAM_PATH, 'data', 'models', 'easyocr')
# lens language code -> EasyOCR code
CODES = {'zh-CN': 'ch_sim', 'zh-TW': 'ch_tra'}


def easyocr_langs(lang_code: str) -> list:
    """EasyOCR pairs every script with English (Japanese, Korean, Chinese, Thai only allow that).

    >>> easyocr_langs('vi'), easyocr_langs('zh-CN'), easyocr_langs('en')
    (['vi', 'en'], ['ch_sim', 'en'], ['en'])
    """
    code = CODES.get(lang_code, lang_code)
    return [code] if code == 'en' else [code, 'en']


@register_OCR('easyocr')
class OCREasy(OCRBase):
    dependencies = ['easyocr', 'torch', 'torchvision']
    _load_model_keys = {'reader'}
    params = {
        'language': {
            'value': 'auto',
            'description': "auto = the project's source language, or an EasyOCR code such as vi, ja, ch_sim, ko.",
            'display_name': 'Language',
        },
        'device': DEVICE_SELECTOR(),
        'description': 'EasyOCR (offline, PyTorch, 80+ languages)',
    }

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reader = None

    def _load_model(self):
        import easyocr
        os.makedirs(MODEL_DIR, exist_ok=True)
        langs = easyocr_langs(cloud_lang(self.get_param_value('language')).lens_lang)
        dev = str(self.get_param_value('device') or DEFAULT_DEVICE)
        try:
            self.reader = easyocr.Reader(langs, gpu=dev.startswith('cuda'), model_storage_directory=MODEL_DIR,
                                         user_network_directory=MODEL_DIR, verbose=False)
        except ValueError as e:  # a language EasyOCR does not have
            raise ModuleRunError(f'easyocr: {e}') from e

    def updateParam(self, param_key, param_content):
        super().updateParam(param_key, param_content)
        if param_key in ('language', 'device'):
            self.reader = None

    def ocr_img(self, img: np.ndarray) -> str:
        if img is None or img.size == 0:
            return ''
        res = self.reader.readtext(np.ascontiguousarray(img[..., :3][..., ::-1]), detail=1, paragraph=False)
        return join_rows([(t, quad_box(b)) for b, t, _ in res], height=img.shape[0])
