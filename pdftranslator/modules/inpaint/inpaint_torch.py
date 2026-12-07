"""Model inpainters ported from BT ``inpaint_default.py``: ``aot``, ``lama_mpe``,
``lama_large_512px``.

They need torch (CPU build is enough; CUDA when available). torch is imported only when a
model is loaded, so the app starts and the OpenCV inpainters work without it; selecting
one of these without torch fails with an install hint. Weights are downloaded into
``data/models`` on first use (sha256-checked) or can be put there by hand.

Pre/post-processing is BT's: resize to ``inpaint_size`` if larger, pad (AOT: to >=128,
LaMa: to a 64-aligned square, by reflection), run, crop, resize back, and keep the
original pixels outside the mask.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from pdftranslator.utils.imgproc_utils import resize_keepasp

from ..base import DEVICE_SELECTOR, TORCH_INSTALL_HINT, require_packages
from ..exceptions import ModuleRunError
from .base import InpainterBase, register_inpainter


def _model_file(module: InpainterBase) -> str:
    from pdftranslator.utils.model_download import ModelDownloadError, ensure_files
    try:
        return ensure_files(module.download_file_list)[0]
    except ModelDownloadError as e:
        raise ModuleRunError('inpainter', module.name, str(e)) from e


def _postprocess(out: np.ndarray, img_original: np.ndarray, mask_original: np.ndarray,
                 pad_bottom: int, pad_right: int, im_h: int, im_w: int) -> np.ndarray:
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    if pad_bottom > 0:
        out = out[:-pad_bottom]
    if pad_right > 0:
        out = out[:, :-pad_right]
    if out.shape[0] != im_h or out.shape[1] != im_w:
        out = cv2.resize(out, (im_w, im_h), interpolation=cv2.INTER_LINEAR)
    return (out * mask_original + img_original * (1 - mask_original)).astype(np.uint8)


def _orig(img: np.ndarray, mask: np.ndarray):
    m = (mask >= 127).astype(np.uint8)[:, :, None]
    return np.copy(img), m


class _TorchInpainter(InpainterBase):
    _load_model_keys = {'model'}

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.model = None

    @property
    def device(self) -> str:
        return self.get_param_value('device')

    @property
    def inpaint_size(self) -> int:
        return int(self.get_param_value('inpaint_size'))

    def _require(self):
        require_packages(self.name, ['torch'], TORCH_INSTALL_HINT)

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)
        if param_key == 'device' and self.model is not None:
            self.model.to(self.device)


@register_inpainter('aot')
class AOTInpainter(_TorchInpainter):
    params = {
        'inpaint_size': {'type': 'selector', 'options': [1024, 2048], 'value': 2048,
                         'display_name': 'Inpaint Size'},
        'device': DEVICE_SELECTOR(),
        'description': 'manga-image-translator AOT inpainter (needs torch; ~22 MB model).',
    }
    dependencies = ['torch']
    download_file_list = [{
        'url': 'https://huggingface.co/dreMaz/mit_models/resolve/main/aot_inpainter.ckpt',
        'sha256_pre_calculated': '878d541c68648969bc1b042a6e997f3a58e49b6c07c5636ad55130736977149f',
        'files': 'data/models/aot_inpainter.ckpt',
    }]

    def _load_model(self):
        self._require()
        path = _model_file(self)
        from .aot import load_aot_model
        self.model = load_aot_model(path, self.device)

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, rects: Optional[List] = None) -> np.ndarray:
        import torch
        im_h, im_w = img.shape[:2]
        img_original, mask_original = _orig(img, mask)
        new_shape = self.inpaint_size if max(img.shape[:2]) > self.inpaint_size else None
        img = resize_keepasp(img, new_shape, stride=None)
        mask = resize_keepasp(mask, new_shape, stride=None)
        h, w = img.shape[:2]
        pad_bottom = 128 - h if h < 128 else 0
        pad_right = 128 - w if w < 128 else 0
        mask = cv2.copyMakeBorder(mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
        img = cv2.copyMakeBorder(img, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
        with torch.no_grad():
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze_(0).float() / 127.5 - 1.0
            mask_t = (torch.from_numpy(mask).unsqueeze_(0).unsqueeze_(0).float() / 255.0 >= 0.5).float()
            img_t, mask_t = img_t.to(self.device), mask_t.to(self.device)
            img_t *= (1 - mask_t)
            out = self.model(img_t, mask_t)
            out = (out.cpu().squeeze_(0).permute(1, 2, 0).numpy() + 1.0) * 127.5
        return _postprocess(out, img_original, mask_original, pad_bottom, pad_right, im_h, im_w)


@register_inpainter('lama_mpe')
class LamaInpainterMPE(_TorchInpainter):
    params = {
        'inpaint_size': {'type': 'selector', 'options': [1024, 2048], 'value': 2048,
                         'display_name': 'Inpaint Size'},
        'device': DEVICE_SELECTOR(),
        'description': 'LaMa with masked positional encoding (needs torch; ~104 MB model).',
    }
    dependencies = ['torch']
    download_file_list = [{
        'url': 'https://huggingface.co/dreMaz/mit_models/resolve/main/lama_mpe.ckpt',
        'sha256_pre_calculated': 'd625aa1b3e0d0408acfd6928aa84f005867aa8dbb9162480346a4e20660786cc',
        'files': 'data/models/lama_mpe.ckpt',
    }]
    use_mpe = True
    large_arch = False

    def _load_model(self):
        self._require()
        path = _model_file(self)
        from .lama import load_lama_mpe
        self.model = load_lama_mpe(path, device='cpu', use_mpe=self.use_mpe, large_arch=self.large_arch)
        self.model.to(self.device)

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, rects: Optional[List] = None) -> np.ndarray:
        import torch
        im_h, im_w = img.shape[:2]
        img_original, mask_original = _orig(img, mask)
        new_shape = self.inpaint_size if max(img.shape[:2]) > self.inpaint_size else None
        # high resolution input could produce cloudy artifacts
        img = resize_keepasp(img, new_shape, stride=None)
        mask = resize_keepasp(mask, new_shape, stride=None)
        h, w = img.shape[:2]
        # align by padding, not resampling, to preserve screentones and mask edges
        longer = (max(h, w) + 63) // 64 * 64
        pad_bottom, pad_right = longer - h, longer - w
        mask = cv2.copyMakeBorder(mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
        img = cv2.copyMakeBorder(img, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
        with torch.no_grad():
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze_(0).float() / 255.0
            mask_t = (torch.from_numpy(mask).unsqueeze_(0).unsqueeze_(0).float() / 255.0 >= 0.5).float()
            rel_pos = direct = None
            if self.use_mpe:
                rp, _, dr = self.model.load_masked_position_encoding(mask_t[0][0].numpy())
                rel_pos = torch.LongTensor(rp).unsqueeze_(0).to(self.device)
                direct = torch.LongTensor(dr).unsqueeze_(0).to(self.device)
            img_t, mask_t = img_t.to(self.device), mask_t.to(self.device)
            img_t *= (1 - mask_t)
            out = self.model(img_t, mask_t, rel_pos, direct)
            out = out.to(device='cpu', dtype=torch.float32).squeeze_(0).permute(1, 2, 0).numpy() * 255
        return _postprocess(out, img_original, mask_original, pad_bottom, pad_right, im_h, im_w)


@register_inpainter('lama_large_512px')
class LamaLarge(LamaInpainterMPE):
    params = {
        'inpaint_size': {'type': 'selector', 'options': [512, 768, 1024, 1536, 2048], 'value': 1536,
                         'display_name': 'Inpaint Size'},
        'device': DEVICE_SELECTOR(),
        'description': 'LaMa large, anime/manga fine-tune (needs torch; ~195 MB model).',
    }
    dependencies = ['torch']
    download_file_list = [{
        'url': 'https://huggingface.co/dreMaz/AnimeMangaInpainting/resolve/main/lama_large_512px.ckpt',
        'sha256_pre_calculated': '11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935',
        'files': 'data/models/lama_large_512px.ckpt',
    }]
    use_mpe = False
    large_arch = True
