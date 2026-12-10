"""meikiocr (rtr46, Apache-2.0; owocr's 'meikiocr' engine): fast offline OCR trained on rendered
Japanese text (games, subtitles, clean manga lettering). Japanese only; up to 48 characters
per line. Models come from Hugging Face (rtr46/meiki.*) on first use."""
from __future__ import annotations

import numpy as np

from .base import OCRBase, join_rows, register_OCR


@register_OCR('meikiocr')
class OCRMeiki(OCRBase):
    dependencies = ['meikiocr', 'onnxruntime', 'huggingface_hub']
    _load_model_keys = {'model'}
    params = {
        'punct_conf_factor': {
            'value': 0.2,
            'description': "Lower = punctuation is kept more easily (owocr uses 0.2).",
            'display_name': 'Punctuation confidence factor',
        },
        'description': 'meikiocr: offline Japanese OCR for rendered text (games, subtitles)',
    }

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.model = None

    def _load_model(self):
        from meikiocr import MeikiOCR
        self.model = MeikiOCR()

    def ocr_img(self, img: np.ndarray) -> str:
        if img is None or img.size == 0:
            return ''
        try:
            f = float(self.get_param_value('punct_conf_factor'))
        except (TypeError, ValueError):
            f = 0.2
        res = self.model.run_ocr(np.ascontiguousarray(img[..., :3][..., ::-1]), punct_conf_factor=f)
        items = []
        for line in res:
            t = (line.get('text') or '').replace('�', ' ')
            boxes = [c['bbox'] for c in line.get('chars', []) if c.get('bbox') is not None]
            box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes),
                   max(b[3] for b in boxes)) if boxes else None
            items.append((t, box))
        return join_rows(items, height=img.shape[0])
