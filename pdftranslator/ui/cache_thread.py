"""Background extraction of the PDF cache (page JPGs, thumbnails, page objects) for the UI;
the work itself runs in a process pool (pdf/cache.py), this thread only waits for it and
reports each finished page."""
from __future__ import annotations

import threading
from typing import Optional, Sequence

from qtpy.QtCore import QThread, Signal

from pdftranslator.utils.logger import logger as LOGGER


class CacheThread(QThread):
    page_ready = Signal(int)
    all_ready = Signal()
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cache = None
        self.first: Sequence[int] = ()
        self.workers = 0
        self.stop_event = threading.Event()

    def start_for(self, cache, first: Sequence[int] = (), workers: int = 0) -> None:
        self.stop()
        self.cache, self.first, self.workers = cache, list(first), workers
        self.stop_event = threading.Event()
        if cache is not None and cache.stale:
            self.start()
        else:
            self.all_ready.emit()

    def stop(self) -> None:
        if self.isRunning():
            self.stop_event.set()
            self.wait(30000)

    def run(self) -> None:
        c = self.cache
        try:
            c.extract(on_page=self.page_ready.emit, workers=self.workers, stop_event=self.stop_event,
                      first=self.first)
        except Exception as e:
            LOGGER.exception('cache extraction failed')
            self.failed.emit(str(e))
            return
        if not self.stop_event.is_set():
            self.all_ready.emit()


def cached_page_path(proj, i: int) -> Optional[str]:
    c = getattr(proj, 'cache', None)
    if c is None or not c.has_raster(i):
        return None
    if int(proj.page(i).raster_dpi) != int(c.dpi):
        return None
    return c.page_jpg(i)
