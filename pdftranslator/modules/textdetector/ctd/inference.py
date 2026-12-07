"""Comic text detector inference (port of BT ``modules/textdetector/ctd/inference.py``).

Changes from BT:
* torch is optional. The CPU backend runs the ONNX export through ``cv2.dnn`` (as BT does
  on CPU) and needs only numpy + OpenCV; the ``.pt`` backend (CUDA/MPS) imports torch and
  the yolov5 modules lazily.
* einops is replaced by numpy reshapes/transposes.
* BT runs yolo block detection + NMS but then groups from text lines only (its result
  is unused), so that step is skipped.
* BT's dataset helper ``model2annotations`` is not ported.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Tuple

import cv2
import numpy as np

from pdftranslator.utils.imgproc_utils import letterbox, square_pad_resize

from ..db_utils import SegDetectorRepresenter
from .blocks import TextBlock, group_output
from .textmask import REFINEMASK_ANNOTATION, REFINEMASK_INPAINT, refine_mask, refine_undetected_mask

CTD_MODEL_PATH = r'data/models/comictextdetector.pt'


def _is_tensor(x) -> bool:
    return type(x).__module__.startswith('torch')


def det_rearrange_forward(
        img: np.ndarray,
        dbnet_batch_forward: Callable[[np.ndarray, str], Tuple[np.ndarray, np.ndarray]],
        tgt_size: int = 1280,
        max_batch_size: int = 4,
        device='cuda',
        crop_as_square=False, verbose=False):
    """Rearrange an extreme-aspect image into square batches before the network (BT).

    Returns DBNet output and mask, or ``(None, None)`` when no rearrangement is needed.
    """

    def _unrearrange(patch_lst: List[np.ndarray], transpose: bool, channel=1, pad_num=0):
        _psize = _h = patch_lst[0].shape[-1]
        _step = int(ph_step * _psize / patch_size)
        _pw = int(_psize / pw_num)
        _h = int(_pw / w * h)
        tgtmap = np.zeros((channel, _h, _pw), dtype=np.float32)
        num_patches = len(patch_lst) * pw_num - pad_num
        for ii, p in enumerate(patch_lst):
            if transpose:
                p = p.transpose(0, 2, 1)                          # c h w -> c w h
            for jj in range(pw_num):
                pidx = ii * pw_num + jj
                rel_t = rel_step_list[pidx]
                t = int(round(rel_t * _h))
                b = min(t + _psize, _h)
                l = jj * _pw
                r = l + _pw
                tgtmap[..., t: b, :] += p[..., : b - t, l: r]
                if pidx > 0:
                    interleave = _psize - _step
                    tgtmap[..., t: t + interleave, :] /= 2.
                if pidx >= num_patches - 1:
                    break
        if transpose:
            tgtmap = tgtmap.transpose(0, 2, 1)
        return tgtmap[None, ...]

    def _patch2batches(patch_lst: List[np.ndarray], p_num: int, transpose: bool):
        arr = np.stack(patch_lst)                                  # (p_num*pw_num) ph pw c
        _, ph_, pw_, c = arr.shape
        arr = arr.reshape(p_num, pw_num, ph_, pw_, c)
        if transpose:   # -> p_num (pw_num pw) ph c
            patches = arr.transpose(0, 1, 3, 2, 4).reshape(p_num, pw_num * pw_, ph_, c)
        else:           # -> p_num ph (pw_num pw) c
            patches = arr.transpose(0, 2, 1, 3, 4).reshape(p_num, ph_, pw_num * pw_, c)
        batches = [[]]
        down_scale_ratio = pad_size = 0
        for patch in patches:
            if len(batches[-1]) >= max_batch_size:
                batches.append([])
            p, down_scale_ratio, pad_h, pad_w = square_pad_resize(np.ascontiguousarray(patch), tgt_size=tgt_size)
            assert pad_h == pad_w
            pad_size = pad_h
            batches[-1].append(p)
        return batches, down_scale_ratio, pad_size

    h, w = img.shape[:2]
    transpose = False
    if h < w:
        transpose = True
        h, w = img.shape[1], img.shape[0]

    asp_ratio = h / w
    down_scale_ratio = h / tgt_size
    if not (down_scale_ratio > 2.5 and asp_ratio > 3):
        return None, None

    if transpose:
        img = img.transpose(1, 0, 2)                               # h w c -> w h c
    pw_num = 1 if crop_as_square else max(int(np.floor(2 * tgt_size / w)), 2)
    patch_size = ph = pw_num * w

    ph_num = int(np.ceil(h / ph))
    ph_step = int((h - ph) / (ph_num - 1)) if ph_num > 1 else 0
    rel_step_list = []
    patch_list = []
    for ii in range(ph_num):
        t = ii * ph_step
        rel_step_list.append(t / h)
        patch_list.append(img[t: t + ph])

    p_num = int(np.ceil(ph_num / pw_num))
    pad_num = p_num * pw_num - ph_num
    for _ in range(pad_num):
        patch_list.append(np.zeros_like(patch_list[0]))

    batches, down_scale_ratio, pad_size = _patch2batches(patch_list, p_num, transpose)

    db_lst, mask_lst = [], []
    for batch in batches:
        db, mask = dbnet_batch_forward(np.array(batch), device=device)
        for d, m in zip(db, mask):
            if pad_size > 0:
                paddb = int(db.shape[-1] / tgt_size * pad_size)
                padmsk = int(mask.shape[-1] / tgt_size * pad_size)
                d = d[..., :-paddb, :-paddb]
                m = m[..., :-padmsk, :-padmsk]
            db_lst.append(d)
            mask_lst.append(m)

    db = _unrearrange(db_lst, transpose, channel=2, pad_num=pad_num)
    mask = _unrearrange(mask_lst, transpose, channel=1, pad_num=pad_num)
    return db, mask


def preprocess_img(img, detect_size=(1024, 1024), device='cpu', bgr2rgb=True, half=False, to_tensor=True):
    if isinstance(detect_size, int):
        detect_size = (detect_size, detect_size)
    if bgr2rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_in, ratio, (dw, dh) = letterbox(img, new_shape=detect_size, auto=False, stride=64)
    if to_tensor:
        import torch
        img_in = img_in.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        img_in = np.array([np.ascontiguousarray(img_in)]).astype(np.float32) / 255
        img_in = torch.from_numpy(img_in).to(device)
        if half:
            img_in = img_in.half()
    return img_in, ratio, int(dw), int(dh)


def postprocess_mask(img, thresh=None):
    if _is_tensor(img):
        img = img.squeeze_().detach().cpu().numpy()
    else:
        img = img.squeeze()
    if thresh is not None:
        img = img > thresh
    img = img * 255
    return img.astype(np.uint8)


class TextDetBaseDNN:
    """ONNX export run by OpenCV DNN (BT ``basemodel.TextDetBaseDNN``; no torch)."""

    def __init__(self, input_size, model_path):
        self.input_size = input_size
        self.model = cv2.dnn.readNetFromONNX(model_path)
        self.uoln = self.model.getUnconnectedOutLayersNames()

    def __call__(self, im_in):
        blob = cv2.dnn.blobFromImage(im_in, scalefactor=1 / 255.0, size=(self.input_size, self.input_size))
        self.model.setInput(blob)
        blks, mask, lines_map = self.model.forward(self.uoln)
        return blks, mask, lines_map


class TextDetector:
    lang_list = ['eng', 'ja', 'unknown']
    langcls2idx = {'eng': 0, 'ja': 1, 'unknown': 2}

    def __init__(self, model_path, detect_size=1024, device='cpu', half=False, nms_thresh=0.35,
                 conf_thresh=0.4, det_rearrange_max_batches=4):
        self.net = None
        self.backend: str = None
        self.detect_size = detect_size
        self.device = device
        self.half = half
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.seg_rep = SegDetectorRepresenter(thresh=0.3)
        self.load_model(model_path)
        self.det_rearrange_max_batches = det_rearrange_max_batches

    def load_model(self, model_path: str):
        if Path(model_path).suffix == '.onnx':
            self.net = TextDetBaseDNN(1024, model_path)
            self.backend = 'opencv'
        else:
            from .basemodel import TextDetBase   # torch + yolov5 modules
            self.net = TextDetBase(model_path, device=self.device, act='leaky', half=self.half)
            self.backend = 'torch'

    def det_batch_forward_ctd(self, batch: np.ndarray, device: str) -> Tuple[np.ndarray, np.ndarray]:
        if self.backend == 'torch':
            import torch
            batch = (batch.astype(np.float32) / 255.).transpose(0, 3, 1, 2)   # n h w c -> n c h w
            batch = torch.from_numpy(np.ascontiguousarray(batch)).to(device)
            _, mask, lines = self.net(batch)
            return lines.cpu().numpy(), mask.cpu().numpy()
        mask_lst, line_lst = [], []
        for b in batch:
            _, mask, lines = self.net(b)
            if mask.shape[1] == 2:     # some versions of opencv return them swapped
                mask, lines = lines, mask
            mask_lst.append(mask)
            line_lst.append(lines)
        return np.concatenate(line_lst, 0), np.concatenate(mask_lst, 0)

    def __call__(self, img, refine_mode=REFINEMASK_INPAINT, keep_undetected_mask=False
                 ) -> Tuple[np.ndarray, np.ndarray, List[TextBlock]]:
        if self.backend == 'torch':
            import torch
            with torch.no_grad():
                return self._detect(img, refine_mode, keep_undetected_mask)
        return self._detect(img, refine_mode, keep_undetected_mask)

    def _detect(self, img, refine_mode, keep_undetected_mask):
        detect_size = self.detect_size if not self.backend == 'opencv' else 1024
        im_h, im_w = img.shape[:2]
        lines_map, mask = det_rearrange_forward(img, self.det_batch_forward_ctd, detect_size,
                                                self.det_rearrange_max_batches, self.device)
        if lines_map is None:
            img_in, ratio, dw, dh = preprocess_img(img, bgr2rgb=False, detect_size=detect_size, device=self.device,
                                                   half=self.half, to_tensor=self.backend == 'torch')
            blks, mask, lines_map = self.net(img_in)
            if self.backend == 'opencv' and mask.shape[1] == 2:
                mask, lines_map = lines_map, mask
            mask = mask.squeeze()
            # BT computes the yolo block boxes but groups from text lines only (blks unused)
            mask = mask[..., :mask.shape[0] - dh, :mask.shape[1] - dw]
            lines_map = lines_map[..., :lines_map.shape[2] - dh, :lines_map.shape[3] - dw]
        if _is_tensor(lines_map):
            lines_map = lines_map.detach().cpu().numpy()

        mask = postprocess_mask(mask)
        lines, scores = self.seg_rep(None, lines_map, height=im_h, width=im_w)
        box_thresh = 0.6
        idx = np.where(scores[0] > box_thresh)
        lines, scores = lines[0][idx], scores[0][idx]

        mask = cv2.resize(mask, (im_w, im_h), interpolation=cv2.INTER_LINEAR)
        lines = [] if lines.size == 0 else lines.astype(np.int64)
        blk_list = group_output([], lines, im_w, im_h, mask, canvas=img)
        mask_refined = refine_mask(img, mask, blk_list, refine_mode=refine_mode)
        if keep_undetected_mask:
            mask_refined = refine_undetected_mask(img, mask, mask_refined, blk_list, refine_mode=refine_mode)
        return mask, mask_refined, blk_list


__all__ = ['TextDetector', 'TextDetBaseDNN', 'CTD_MODEL_PATH', 'REFINEMASK_INPAINT', 'REFINEMASK_ANNOTATION']
