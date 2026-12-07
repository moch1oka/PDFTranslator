"""ComicTextDetector (port of BT ``modules/textdetector/detector_ctd.py``).

* device ``cpu``: the ONNX export through OpenCV DNN (``comictextdetector.pt.onnx``,
  ~90 MB). Needs only numpy + OpenCV — no torch.
* device ``cuda``: the torch checkpoint (``comictextdetector.pt``); needs torch +
  torchvision + Pillow.

Model files are downloaded on first use into ``data/models`` (sha256-checked) or can be
put there by hand. BT text lines (4-point quads in image pixels) become ``LineInfo`` boxes
of a ``PdfTextBlock``, one line each (never joined). Text is left empty for OCR.

Tall lines are "vertical" for CTD. With English source text these are usually Latin
lines drawn sideways, so ``vertical_lines='rotated'`` (default) keeps them horizontal
with ``angle`` 270 (reads top-to-bottom) or 90; ``'stacked'`` keeps BT's CJK meaning
(direction ``v``).
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from pdftranslator.utils.textblock import LineInfo, PdfTextBlock

from ..base import DEVICE_SELECTOR, TORCH_INSTALL_HINT, require_packages
from .base import TextDetectorBase, register_textdetectors

def ctd_block_to_pdf(blk, vertical_mode: str = 'rotated', vertical_angle: int = 270) -> PdfTextBlock:
    """BT ctd ``TextBlock`` (pixel quads) -> ``PdfTextBlock`` in the same pixel space.

    >>> from pdftranslator.modules.textdetector.ctd.blocks import TextBlock
    >>> b = TextBlock([10, 10, 30, 110], [[[10, 10], [30, 10], [30, 110], [10, 110]]], vertical=True)
    >>> p = ctd_block_to_pdf(b)
    >>> p.direction, p.angle, p.lines[0].bbox
    ('h', 270, [10.0, 10.0, 30.0, 110.0])
    >>> ctd_block_to_pdf(b, 'stacked').direction
    'v'
    """
    lines = []
    for q in blk.lines:
        a = np.asarray(q, dtype=np.float64).reshape(-1, 2)
        lines.append(LineInfo(bbox=[float(a[:, 0].min()), float(a[:, 1].min()),
                                    float(a[:, 0].max()), float(a[:, 1].max())]))
    pb = PdfTextBlock(xyxy=[float(v) for v in blk.xyxy], source='image', lines=lines,
                      text=[''] * len(lines))
    if blk.vertical:
        if vertical_mode == 'stacked':
            pb.direction = 'v'
        else:
            pb.angle = int(vertical_angle) % 360
    if lines:   # block box = union of its lines (BT may keep a wider yolo box)
        pb.xyxy = [min(l.bbox[0] for l in lines), min(l.bbox[1] for l in lines),
                   max(l.bbox[2] for l in lines), max(l.bbox[3] for l in lines)]
    return pb


@register_textdetectors('ctd')
class ComicTextDetector(TextDetectorBase):

    params = {
        'detect_size': {'type': 'selector', 'options': [896, 1024, 1152, 1280], 'value': 1280,
                        'display_name': 'Detect Size'},
        'det_rearrange_max_batches': {'type': 'selector', 'options': [1, 2, 4, 6, 8, 12, 16, 24, 32], 'value': 4,
                                      'display_name': 'Max split batch size'},
        'device': DEVICE_SELECTOR(),
        'vertical_lines': {'type': 'selector', 'options': ['rotated', 'stacked'], 'value': 'rotated',
                           'display_name': 'Tall lines are'},
        'rotated_angle': {'type': 'selector', 'options': [270, 90], 'value': 270,
                          'display_name': 'Sideways text angle'},
        'mask dilate size': 3,
        'description': 'ComicTextDetector (BT). CPU: ONNX via OpenCV, no torch. '
                       'Model downloaded to data/models on first use.',
    }
    _load_model_keys = {'model'}
    download_file_list = [
        {'url': 'https://huggingface.co/dreMaz/mit_models/resolve/main/comictextdetector.pt',
         'files': 'data/models/comictextdetector.pt',
         'sha256_pre_calculated': '1f90fa60aeeb1eb82e2ac1167a66bf139a8a61b8780acd351ead55268540cccb'},
        {'url': 'https://huggingface.co/dreMaz/mit_models/resolve/main/comictextdetector.pt.onnx',
         'files': 'data/models/comictextdetector.pt.onnx',
         'sha256_pre_calculated': '1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f'},
    ]

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.model = None

    @property
    def device(self) -> str:
        return self.get_param_value('device')

    def _load_model(self):
        from pdftranslator.utils.model_download import ModelDownloadError, ensure_files

        from ..exceptions import ModuleRunError
        if self.device != 'cpu':
            require_packages('ctd (GPU)', ['torch', 'torchvision', 'PIL'], TORCH_INSTALL_HINT)
        try:
            torch_ckpt, onnx = self.download_file_list
            path = ensure_files([onnx if self.device == 'cpu' else torch_ckpt])[0]
        except ModelDownloadError as e:
            raise ModuleRunError('textdetector', 'ctd', str(e)) from e
        from .ctd import CTDModel
        self.model = CTDModel(path, detect_size=int(self.get_param_value('detect_size')), device=self.device,
                              det_rearrange_max_batches=int(self.get_param_value('det_rearrange_max_batches')))

    def _detect(self, img: np.ndarray, proj=None) -> Tuple[np.ndarray, List[PdfTextBlock]]:
        _, mask, blk_list = self.model(img)
        ksize = int(self.get_param_value('mask dilate size'))
        if ksize > 0:
            element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ksize + 1, 2 * ksize + 1), (ksize, ksize))
            mask = cv2.dilate(mask, element)
        mode = self.get_param_value('vertical_lines')
        ang = int(self.get_param_value('rotated_angle'))
        return mask, [ctd_block_to_pdf(b, mode, ang) for b in blk_list if len(b.lines)]

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)
        if param_key in ('device', 'detect_size', 'det_rearrange_max_batches') and self.model is not None:
            self.unload_model()   # reloaded with the new setting on next use
