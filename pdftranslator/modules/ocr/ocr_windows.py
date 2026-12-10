"""Windows built-in OCR (ported from BT ``modules/ocr/ocr_windows.py``).

Change vs BT: the engine is created in ``_load_model`` (BT probed language packs at import
time, which ran WinRT code during registry scanning). Requires ``winsdk`` and a Windows OCR
language pack (English is installed with most English/Vietnamese Windows setups).
"""
import asyncio
import platform

import cv2
import numpy as np

from .base import OCRBase, register_OCR


def _winrt():
    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage.streams import DataWriter
    return Language, BitmapPixelFormat, SoftwareBitmap, OcrEngine, DataWriter


SOURCE_TAGS = {'English': 'en-US', 'Tiếng Việt': 'vi-VN', '日本語': 'ja-JP', '简体中文': 'zh-Hans-CN',
               '繁體中文': 'zh-Hant-TW', '한국어': 'ko-KR', 'Français': 'fr-FR', 'Deutsch': 'de-DE',
               'Español': 'es-ES', 'русский язык': 'ru-RU'}


def resolve_tag(tag: str) -> str:
    """'auto' (or empty): the OCR language follows the translation source language.

    >>> resolve_tag('ja-JP')
    'ja-JP'
    """
    if tag and tag.lower() != 'auto':
        return tag
    from pdftranslator.utils.config import pcfg
    return SOURCE_TAGS.get(pcfg.module.translate_source, 'en-US')


# Microsoft ships no Windows OCR recognizer for these: "Language.OCR~~~vi-VN~0.0.1.0" reports
# success on install but adds nothing (checked on Windows 11 26200).
NO_OCR_PACK = {'vi': 'Vietnamese', 'th': 'Thai', 'he': 'Hebrew', 'hi': 'Hindi'}


def no_ocr_pack(tag: str) -> bool:
    """Windows has no OCR recognizer for this language.

    >>> no_ocr_pack('vi-VN'), no_ocr_pack('en-US')
    (True, False)
    """
    return tag.split('-')[0].lower() in NO_OCR_PACK


def install_hint(tag: str) -> str:
    """What to tell the user when no engine exists for ``tag``.

    >>> install_hint('vi-VN').startswith('Windows OCR has no Vietnamese')
    True
    >>> 'Language.OCR~~~ja-JP' in install_hint('ja-JP')
    True
    """
    name = NO_OCR_PACK.get(tag.split('-')[0].lower())
    if name:
        return (f'Windows OCR has no {name} recognizer (Microsoft does not ship one, installing a language '
                f'pack does not help). Use "google_screen_ai_ocr" or "oneocr" (offline), "google_lens" or '
                f'"bing_ocr" instead.')
    return (f'Install the Windows OCR language pack in an administrator PowerShell: '
            f'Add-WindowsCapability -Online -Name "Language.OCR~~~{tag}~0.0.1.0" '
            f'(or Settings > Time & language > Language > add the language with "Optical character recognition")')


def available_languages():
    if platform.system() != 'Windows':
        return []
    try:
        _, _, _, OcrEngine, _ = _winrt()
        return [(l.display_name, l.language_tag) for l in OcrEngine.available_recognizer_languages]
    except Exception:
        return []


@register_OCR('windows_ocr')
class OCRWindows(OCRBase):
    dependencies = ['winsdk']
    params = {
        'language_tag': {'type': 'editor', 'value': 'auto', 'display_name': 'Language tag (auto, en-US, ja-JP...; no Vietnamese)',
                         'description': 'auto: follow the translation source language'},
        'upscale_min_height': {'value': 40, 'display_name': 'Upscale crops shorter than (px)'},
        'description': 'Windows.Media.Ocr (needs an OCR language pack).',
    }
    _load_model_keys = {'engine'}

    def __init__(self, **params):
        super().__init__(**params)
        self.engine = None

    def _load_model(self):
        if platform.system() != 'Windows':
            raise RuntimeError('Windows OCR is only available on Windows.')
        Language, _, _, OcrEngine, _ = _winrt()
        tag = resolve_tag(self.get_param_value('language_tag'))
        engine = OcrEngine.try_create_from_language(Language(tag))
        if engine is None:
            langs = ', '.join(t for _, t in available_languages()) or 'none'
            raise RuntimeError(f'No Windows OCR language pack for "{tag}" (installed: {langs}). {install_hint(tag)}')
        self.engine = engine
        self._tag = tag

    def all_model_loaded(self) -> bool:
        # 'auto' follows the source language: reload when it changed
        ok = super().all_model_loaded()
        if ok and getattr(self, '_tag', None) != resolve_tag(self.get_param_value('language_tag')):
            self.unload_model()
            return False
        return ok

    def updateParam(self, param_key, param_content):
        super().updateParam(param_key, param_content)
        if param_key == 'language_tag':
            self.unload_model()

    def ocr_img(self, img: np.ndarray) -> str:
        _, BitmapPixelFormat, SoftwareBitmap, _, DataWriter = _winrt()
        min_h = int(self.get_param_value('upscale_min_height'))
        if img.shape[0] < min_h:
            f = min_h / max(1, img.shape[0])
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        rgba = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)
        h, w = rgba.shape[:2]
        writer = DataWriter()
        writer.write_bytes(rgba.tobytes())
        sb = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.RGBA8, w, h)

        async def run():
            return await self.engine.recognize_async(sb)

        result = asyncio.run(run())
        return '\n'.join(line.text for line in result.lines)
