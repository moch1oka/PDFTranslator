"""OCRBase reads the crops of a page in parallel for cloud engines (parallel_requests > 1)."""
import threading
import time

import numpy as np
import pytest

from pdftranslator.modules.exceptions import ModuleRunError
from pdftranslator.modules.ocr.base import OCRBase
from pdftranslator.utils.textblock import LineInfo, PdfTextBlock


class FakeCloud(OCRBase):
    params = {}

    def __init__(self, threads=8, fail_on=None):
        super().__init__()
        self.threads, self.fail_on = threads, fail_on
        self.active = self.peak = 0
        self.lock = threading.Lock()

    def parallel_requests(self):
        return self.threads

    def all_model_loaded(self):
        return True

    def ocr_img(self, img):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        k = int(img[0, 0, 0])  # line number painted into the crop
        if k == self.fail_on:
            raise ModuleRunError('fake: HTTP 429')
        return f'line {k}'


def _page(n_blocks=4, lines=5):
    img = np.zeros((n_blocks * lines * 20, 200, 3), np.uint8)
    blks, k = [], 0
    for b in range(n_blocks):
        lns = []
        for _ in range(lines):
            y = k * 20
            img[y:y + 20, :, 0] = k
            lns.append(LineInfo(bbox=[20, y + 4, 180, y + 16]))
            k += 1
        blks.append(PdfTextBlock([20, lns[0].bbox[1], 180, lns[-1].bbox[3]], source='image', lines=lns))
    return img, blks


def test_parallel_keeps_order():
    img, blks = _page()
    m = FakeCloud(threads=8)
    m.run_ocr(img, blks)
    assert [b.text for b in blks] == [[f'line {b * 5 + i}' for i in range(5)] for b in range(4)]
    assert m.peak > 1


def test_serial_engine_one_at_a_time():
    img, blks = _page(2, 3)
    m = FakeCloud(threads=1)
    m.run_ocr(img, blks)
    assert m.peak == 1 and blks[1].text == ['line 3', 'line 4', 'line 5']


def test_engine_error_stops_page_untouched():
    img, blks = _page()
    m = FakeCloud(threads=8, fail_on=7)
    with pytest.raises(ModuleRunError, match='429'):
        m.run_ocr(img, blks)
    assert all(not b.has_text() for b in blks)


def test_stop_leaves_blocks_untouched():
    img, blks = _page()
    m = FakeCloud(threads=4)
    ev = threading.Event()
    ev.set()
    m.set_stop_event(ev)
    m.run_ocr(img, blks)
    assert all(not b.has_text() for b in blks)
