"""Page list with thumbnails (BT ``PageListView``). Thumbnails are rendered off the main
thread (PyMuPDF, own document handle) and handed over as ``QImage``."""
from __future__ import annotations

from typing import Optional

import pymupdf as fitz
from qtpy.QtCore import QSize, Qt, QThread, Signal
from qtpy.QtGui import QIcon, QImage, QPixmap
from qtpy.QtWidgets import QListWidget, QListWidgetItem

from pdftranslator.utils.shared import PAGELIST_THUMBNAIL_SIZE


class ThumbThread(QThread):
    thumb_ready = Signal(int, QImage)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pdf_path = ''
        self._abort = False

    def setup(self, pdf_path: str) -> None:
        self.pdf_path = pdf_path
        self._abort = False

    def abort(self) -> None:
        self._abort = True

    def run(self) -> None:
        try:
            doc = fitz.open(self.pdf_path)
        except Exception:
            return
        side = PAGELIST_THUMBNAIL_SIZE * 2
        for i, page in enumerate(doc):
            if self._abort:
                break
            z = side / max(page.rect.width, page.rect.height)
            pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
            img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888).copy()
            self.thumb_ready.emit(i, img)
        doc.close()


class PageListView(QListWidget):
    page_selected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('PageListView')
        self.setIconSize(QSize(PAGELIST_THUMBNAIL_SIZE, PAGELIST_THUMBNAIL_SIZE))
        self.setMinimumWidth(150)
        self.setMaximumWidth(320)
        self.thumbs = ThumbThread(self)
        self.thumbs.thumb_ready.connect(self.on_thumb)
        self.currentRowChanged.connect(self._row_changed)

    def load(self, pdf_path: str, page_count: int) -> None:
        if self.thumbs.isRunning():
            self.thumbs.abort()
            self.thumbs.wait(5000)
        self.blockSignals(True)
        self.clear()
        for i in range(page_count):
            it = QListWidgetItem(self.tr('Page {}').format(i + 1))
            it.setData(Qt.ItemDataRole.UserRole, i)
            self.addItem(it)
        self.blockSignals(False)
        self.thumbs.setup(pdf_path)
        self.thumbs.start()

    def on_thumb(self, idx: int, img: QImage) -> None:
        it = self.item(idx)
        if it is not None:
            it.setIcon(QIcon(QPixmap.fromImage(img)))

    def set_page_status(self, idx: int, n_blocks: int, n_caution: int, finished: int) -> None:
        it = self.item(idx)
        if it is None:
            return
        txt = self.tr('Page {}').format(idx + 1)
        if n_blocks:
            txt += f'\n{n_blocks} box'
        if n_caution:
            txt += f' · ⚠{n_caution}'
        it.setText(txt)

    def set_current(self, idx: int) -> None:
        if self.currentRow() != idx:
            self.blockSignals(True)
            self.setCurrentRow(idx)
            self.blockSignals(False)

    def _row_changed(self, row: int) -> None:
        if row >= 0:
            self.page_selected.emit(row)

    def shutdown(self) -> None:
        if self.thumbs.isRunning():
            self.thumbs.abort()
            self.thumbs.wait(5000)
