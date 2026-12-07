"""CTD port without the network: a stub replaces the ONNX net so the BT post-processing
(DB line extraction, grouping, mask refine) and the PdfTextBlock conversion run for real.
The real model is exercised by ``tests/run_e2e.py --detector ctd`` when it is installed."""
import os.path as osp
import shutil
import sys

import cv2
import numpy as np
import pytest

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)

from pdftranslator.modules import build_module  # noqa: E402
from pdftranslator.modules.textdetector.ctd.inference import TextDetector  # noqa: E402

DATA = osp.join(ROOT, 'tests', 'data')


class StubNet:
    """Stands in for ``TextDetBaseDNN``: text = dark pixels; each line (dark pixels closed
    along x) becomes a centred band 0.4 x its height, like DB's shrunk text kernel that
    ``unclip`` (ratio 1.5) grows back to ~ the line box. Works at the letterboxed size."""

    def __call__(self, im_in):
        gray = cv2.cvtColor(im_in, cv2.COLOR_RGB2GRAY)
        text = (gray < 128).astype(np.float32)
        closed = cv2.morphologyEx(text, cv2.MORPH_CLOSE, np.ones((9, 25), np.uint8)).astype(np.uint8)
        lines = np.zeros_like(text)
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed)
        for x, y, w, h, area in stats[1:]:
            if h < 6:
                continue
            s = max(2, int(round(0.4 * h)))
            y0 = y + (h - s) // 2
            lines[y0:y0 + s, x + s // 2: x + w - s // 2] = 1
        db = np.stack([lines, lines])[None]           # (1, 2, H, W): shrink, threshold
        return None, text[None, None], db


def _ctd():
    det = TextDetector.__new__(TextDetector)   # no model file: wire the stub in by hand
    from pdftranslator.modules.textdetector.db_utils import SegDetectorRepresenter
    det.net, det.backend, det.detect_size, det.device, det.half = StubNet(), 'opencv', 1024, 'cpu', False
    det.conf_thresh, det.nms_thresh, det.det_rearrange_max_batches = 0.4, 0.35, 4
    det.seg_rep = SegDetectorRepresenter(thresh=0.3)
    return det


def _page(lines, size=(700, 500)):
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    for y, txt in lines:
        cv2.putText(img, txt, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def test_ctd_postprocess_groups_lines():
    img = _page([(80, 'Chapter One'), (110, 'A storm was coming'), (140, 'over the quiet town.'),
                 (380, 'Far away note')])
    mask, mask_refined, blks = _ctd()(img)
    assert mask.shape == img.shape[:2] and mask_refined.shape == img.shape[:2]
    assert sorted(len(b.lines) for b in blks) == [1, 3]           # paragraph + lone line
    para = max(blks, key=lambda b: len(b.lines))
    tops = [min(p[1] for p in q) for q in para.lines]
    assert tops == sorted(tops) and not para.vertical


def test_ctd_detector_on_pdf(tmp_path, monkeypatch):
    """The registered 'ctd' detector on t1 (hardsub image): three line boxes (never
    joined), image source, pt metrics, mask kept for inpainting."""
    from pdftranslator.utils.proj_pdftrans import ProjPdfTrans
    dst = tmp_path / 't1.pdf'
    shutil.copyfile(osp.join(DATA, 't1_hardsub_plain.pdf'), dst)
    proj = ProjPdfTrans().load(str(dst))
    det = build_module('textdetector', 'ctd', {})
    det.model = _ctd()
    res = det.detect_page(proj, 0, [])
    # BT merges lines only when the gap is < ~0.6 x font size; t1's pitch is looser, so
    # blocks may be per line. What matters: one box per drawn line, text left for OCR.
    lines = sorted(ln.bbox for b in res.blocks for ln in b.lines)
    assert len(lines) == 3, [(b.xyxy, len(b.lines)) for b in res.blocks]
    for b in res.blocks:
        assert b.source == 'image' and b.det_model == 'ctd' and b.text == [''] * len(b.lines)
        assert b.angle == 0 and b.direction == 'h' and 12 < b.font_size < 40
    assert res.masks and next(iter(res.masks.values())).any()


def test_ctd_model_missing_is_clear(monkeypatch):
    from pdftranslator.modules.exceptions import ModuleRunError
    from pdftranslator.utils import model_download
    det = build_module('textdetector', 'ctd', {})

    def no_net(*a, **k):
        raise model_download.ModelDownloadError('offline')
    monkeypatch.setattr(model_download, '_download', no_net)
    monkeypatch.setattr(model_download, '_abs', lambda p: osp.join(str(ROOT), 'tests', 'no_such_dir', osp.basename(p)))
    with pytest.raises(ModuleRunError, match='offline'):
        det.load_model()
