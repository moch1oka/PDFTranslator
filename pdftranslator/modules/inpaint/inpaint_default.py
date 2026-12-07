"""Default inpainters ported from BT ``inpaint_default.py`` (OpenCV, no model)."""
from typing import List, Optional

import cv2
import numpy as np

from .base import InpainterBase, register_inpainter


@register_inpainter('opencv-tela')
class OpenCVInpainter(InpainterBase):
    params = {
        'radius': {'value': 3, 'display_name': 'Inpaint radius'},
        'method': {'type': 'selector', 'options': ['ns', 'telea'], 'value': 'ns'},
        'description': 'OpenCV inpaint (cv2.inpaint), CPU, no model.',
    }

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, rects: Optional[List] = None) -> np.ndarray:
        flag = cv2.INPAINT_NS if self.get_param_value('method') == 'ns' else cv2.INPAINT_TELEA
        return cv2.inpaint(img, mask, int(self.get_param_value('radius')), flag)


@register_inpainter('fill_bg')
class FillBackgroundInpainter(InpainterBase):
    """Fill masked pixels with the median colour of the surrounding ring (flat backgrounds)."""
    params = {'description': 'Fill with surrounding background colour (fast, flat backgrounds).'}

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, rects: Optional[List] = None) -> np.ndarray:
        ring = cv2.dilate(mask, np.ones((9, 9), np.uint8)) & ~mask
        out = img.copy()
        px = img[ring > 0]
        if px.size:
            out[mask > 0] = np.median(px, axis=0).astype(np.uint8)
        return out
