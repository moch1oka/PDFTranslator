# Ported from BallonsTranslator (GPL-3.0) modules/ocr/ocr_mit.py.
"""manga-image-translator OCR models (mit48px, mit48px_ctc). BT feeds them text-line regions
cut by ``collect_textblock_regions``; here every line crop from ``OCRBase.run_ocr`` is
resized to the model's 48 px line height (vertical lines are turned so they read left to
right) and recognised on its own."""
import os.path as osp
from typing import List

import cv2
import numpy as np

from pdftranslator.utils.shared import PROGRAM_PATH

from .base import DEVICE_SELECTOR, OCRBase, register_OCR


class _Line:
    """Minimal stand-in for BT's TextBlock: collects the recognised text."""
    def __init__(self):
        self.text: List[str] = []

    def update_font_colors(self, *a, **k):
        pass


def line_region(img: np.ndarray, height: int = 48, maxwidth: int = 8100) -> np.ndarray:
    """RGB line crop -> (height, w, 3) uint8 region the MIT models expect.

    >>> line_region(np.zeros((20, 100, 3), np.uint8)).shape
    (48, 240, 3)
    >>> line_region(np.zeros((200, 20, 3), np.uint8)).shape  # vertical: turned
    (48, 480, 3)
    """
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img[..., :3]
    h, w = img.shape[:2]
    if h > w * 1.5:
        img = np.rot90(img)  # top of a vertical line becomes its left end
        h, w = w, h
    nw = max(1, min(maxwidth, int(round(w * height / max(1, h)))))
    return np.ascontiguousarray(cv2.resize(img, (nw, height), interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC))


class MITModels(OCRBase):
    _load_model_keys = {'model'}
    download_on_load = True

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.model = None

    @property
    def chunk_size(self) -> int:
        return int(self.get_param_value('chunk_size'))

    @property
    def device(self) -> str:
        return self.get_param_value('device')

    def ocr_img(self, img: np.ndarray, **kwargs) -> str:
        line = _Line()
        self.model([line], [line_region(img, self.model.text_height, self.model.maxwidth)], [0], chunk_size=1)
        return ' '.join(line.text)

    def updateParam(self, param_key: str, param_content):
        if param_key == 'device' and self.device != param_content and self.model is not None:
            self.model.to(param_content)
        super().updateParam(param_key, param_content)


@register_OCR('mit48px_ctc')
class OCRMIT48pxCTC(MITModels):
    dependencies = ['torch', 'einops']
    params = {
        'chunk_size': {'type': 'selector', 'options': [8, 16, 24, 32], 'value': 16, 'display_name': 'Chunk Size'},
        'device': DEVICE_SELECTOR(),
        'description': 'OCRMIT48pxCTC (manga-image-translator)',
    }
    download_file_list = [{
        'url': 'https://huggingface.co/dreMaz/mit_models/resolve/main/ocr-ctc.zip',
        'files': ['ocr-ctc.ckpt', 'alphabet-all-v5.txt'],
        'sha256_pre_calculated': ['8b0837a24da5fde96c23ca47bb7abd590cd5b185c307e348c6e0b7238178ed89', None],
        'save_files': ['data/models/mit48pxctc_ocr.ckpt', 'data/alphabet-all-v5.txt'],
        'archived_files': 'ocr-ctc.zip',
        'archive_sha256_pre_calculated': 'fc61c52f7a811bc72c54f6be85df814c6b60f63585175db27cb94a08e0c30101',
    }]

    def _load_model(self):
        from .mit48px_ctc import OCR48pxCTC
        self.model = OCR48pxCTC(osp.join(PROGRAM_PATH, 'data/models/mit48pxctc_ocr.ckpt'), self.device)


@register_OCR('mit48px')
class OCRMIT48px(MITModels):
    dependencies = ['torch', 'einops']
    params = {
        'chunk_size': {'type': 'selector', 'options': [8, 16, 24, 32], 'value': 16, 'display_name': 'Chunk Size'},
        'device': DEVICE_SELECTOR(),
        'description': 'OCRMIT48px (manga-image-translator)',
    }
    download_file_list = [{
        'url': 'https://huggingface.co/dreMaz/mit_models/resolve/main/ocr48px.zip',
        'save_files': ['data/models/ocr_ar_48px.ckpt', 'data/alphabet-all-v7.txt'],
        'files': ['ocr48px/ocr_ar_48px.ckpt', 'ocr48px/alphabet-all-v7.txt'],
        'sha256_pre_calculated': ['29daa46d080818bb4ab239a518a88338cbccff8f901bef8c9db191a7cb97671d', None],
        'archived_files': 'ocr48px.zip',
        'archive_sha256_pre_calculated': 'c9e09b46510e78563ca0a645aba1bad5e81d90e4f2b9f94c23810c9cdce72aa8',
    }]

    def _load_model(self):
        from .mit48px import Model48pxOCR
        self.model = Model48pxOCR(osp.join(PROGRAM_PATH, 'data/models/ocr_ar_48px.ckpt'), self.device)
