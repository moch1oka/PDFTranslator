"""RapidOCR (PaddleOCR PP-OCRv6 / v5 models on ONNX Runtime), as owocr uses it: line
detection + recognition, models downloaded by rapidocr into data/models/rapidocr.

``ppv6_onnx`` only runs PP-OCRv6's recognizer on our line boxes; this one also finds the lines
inside each crop (a detector box that holds two rows, a cell split by a gap) and offers the
PP-OCRv5 per-language recognizers (Latin with Vietnamese, Korean, Cyrillic, Thai, Greek...).
"""
from __future__ import annotations

import os.path as osp

import numpy as np

from pdftranslator.utils.shared import PROGRAM_PATH

from ..exceptions import ModuleRunError
from .base import OCRBase, join_rows, quad_box, register_OCR
from .cloud_common import cloud_lang

MODEL_DIR = osp.join(PROGRAM_PATH, 'data', 'models', 'rapidocr')
MODELS = {
    # option: (OCRVersion, det ModelType, rec ModelType, per-language rec); 'auto' is resolved by language
    'PP-OCRv6 multilingual (medium)': ('PP-OCRv6', 'medium', 'medium', False),
    'PP-OCRv6 multilingual (small)': ('PP-OCRv6', 'small', 'small', False),
    'PP-OCRv6 multilingual (tiny)': ('PP-OCRv6', 'tiny', 'tiny', False),
    'PP-OCRv5 per language (mobile)': ('PP-OCRv5', 'mobile', 'mobile', True),
    'PP-OCRv5 Chinese/Japanese (server)': ('PP-OCRv5', 'server', 'server', False),
}
# lens language code -> PP-OCRv5 recognizer (owocr's map, more languages)
V5_REC = {'zh-CN': 'ch', 'ja': 'ch', 'zh-TW': 'chinese_cht', 'ko': 'korean', 'en': 'en', 'ru': 'eslav',
          'uk': 'eslav', 'th': 'th', 'ar': 'arabic', 'hi': 'devanagari', 'ta': 'ta'}


V6_LANG = {'zh-CN': 'ch', 'zh-TW': 'chinese_cht', 'ja': 'japan'}
# languages rapidocr routes to the PP-OCRv6 models (its own list); others need a PP-OCRv5 recognizer
V6_LANGS = set('af az bs ca ch chinese_cht cs cy da de en es et eu fi fr ga hr hu id is it japan ku la lb lt lv mi '
               'ms mt nl no oc pl pt qu rm ro rs_latin sk sl sq sv sw tl tr uz vi'.split())


def auto_model(lang_code: str) -> str:
    """PP-OCRv6 (small) where it has the language, else the PP-OCRv5 recognizer of it.

    >>> auto_model('ja'), auto_model('ko'), auto_model('ru')
    ('PP-OCRv6 multilingual (small)', 'PP-OCRv5 per language (mobile)', 'PP-OCRv5 per language (mobile)')
    """
    return 'PP-OCRv6 multilingual (small)' if v6_lang_for(lang_code) in V6_LANGS else 'PP-OCRv5 per language (mobile)'


def v6_lang_for(lang_code: str) -> str:
    """PP-OCRv6 language name (one model, but rapidocr wants the language: Latin scripts,
    Chinese, Japanese; not Korean, Cyrillic, Thai).

    >>> v6_lang_for('vi'), v6_lang_for('ja'), v6_lang_for('zh-TW')
    ('vi', 'japan', 'chinese_cht')
    """
    return V6_LANG.get(lang_code, lang_code)


def v5_rec_for(lang_code: str) -> str:
    """PP-OCRv5 recognizer for a language; Latin covers Vietnamese, French, German...

    >>> v5_rec_for('vi'), v5_rec_for('ja'), v5_rec_for('ru')
    ('latin', 'ch', 'eslav')
    """
    return V5_REC.get(lang_code, 'latin')


@register_OCR('rapidocr')
class OCRRapid(OCRBase):
    dependencies = ['rapidocr', 'onnxruntime']
    _load_model_keys = {'engine'}
    params = {
        'model': {
            'type': 'selector',
            'options': ['auto', 'PP-OCRv6 multilingual (medium)', 'PP-OCRv6 multilingual (small)',
                        'PP-OCRv6 multilingual (tiny)', 'PP-OCRv5 per language (mobile)',
                        'PP-OCRv5 Chinese/Japanese (server)'],  # literal: read without importing (= MODELS)
            'value': 'auto',
            'description': 'auto: PP-OCRv6 small for Latin scripts, Chinese and Japanese, the PP-OCRv5 recognizer '
                           'of the language for Korean, Cyrillic, Thai, Arabic... Note: PaddleOCR models miss many '
                           'Vietnamese letters (ữ, ờ, ạ...); for Vietnamese use google_lens, bing_ocr, easyocr or oneocr.',
        },
        'language': {
            'value': 'auto',
            'description': "For PP-OCRv5 per language: auto = the project's source language, or a code such as vi, ko, ru.",
            'display_name': 'Language',
        },
        'detect_lines': {
            'type': 'checkbox',
            'value': False,
            'description': 'Run the text detector on each crop first: for boxes that may hold several rows '
                           '(raster detectors). Off: every crop is one line (pdf text layer, OCR layer), ~30x faster.',
            'display_name': 'Detect lines in crop',
        },
        'description': 'RapidOCR: PaddleOCR PP-OCRv6/v5 on ONNX Runtime (offline, CPU)',
    }

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.engine = None

    def _load_model(self):
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR  # noqa: F401
        code = cloud_lang(self.get_param_value('language')).lens_lang
        name = self.get_param_value('model')
        if name not in MODELS:
            name = auto_model(code)
        ver, det_t, rec_t, per_lang = MODELS[name]
        if ver == 'PP-OCRv6':
            det_lang = rec_lang = v6_lang_for(code)
        else:
            det_lang = LangDet.CH
            rec_lang = LangRec(v5_rec_for(code) if per_lang else 'ch')
        p = {
            'Global.model_root_dir': MODEL_DIR,
            'Global.log_level': 'error',
            'Det.engine_type': EngineType.ONNXRUNTIME, 'Det.lang_type': det_lang,
            'Det.model_type': ModelType(det_t), 'Det.ocr_version': OCRVersion(ver),
            'Rec.engine_type': EngineType.ONNXRUNTIME,
            'Rec.model_type': ModelType(rec_t), 'Rec.ocr_version': OCRVersion(ver),
        }
        p['Rec.lang_type'] = rec_lang
        try:
            self.engine = RapidOCR(params=p)
        except Exception as e:
            hint = ' Pick "PP-OCRv5 per language" for Korean, Cyrillic, Thai, Arabic...' if ver == 'PP-OCRv6' else ''
            raise ModuleRunError(f'rapidocr: could not load {self.get_param_value("model")}: {str(e)[:300]}.{hint}') from e

    def updateParam(self, param_key, param_content):
        super().updateParam(param_key, param_content)
        if param_key in ('model', 'language'):
            self.engine = None

    def ocr_img(self, img: np.ndarray) -> str:
        if img is None or img.size == 0:
            return ''
        bgr = np.ascontiguousarray(img[..., :3][..., ::-1])
        if self.get_param_value('detect_lines'):
            r = self.engine(bgr, use_cls=False)
            if getattr(r, 'boxes', None) is not None and len(r.boxes):
                return join_rows([(t, quad_box(b)) for b, t in zip(r.boxes, r.txts)], height=img.shape[0])
        r = self.engine(bgr, use_det=False, use_cls=False)  # nothing detected: the crop is one line
        txts = getattr(r, 'txts', None) or ()
        return ' '.join(t for t in txts if t)
