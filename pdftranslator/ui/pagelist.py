"""Page list with thumbnails (BT ``PageListView``). Thumbnails are rendered off the main
thread (PyMuPDF, own document handle) and handed over as ``QImage``."""
from __future__ import annotations

import os.path as osp
from typing import Optional

import pymupdf as fitz
from qtpy.QtCore import QSize, Qt, QThread, Signal
from qtpy.QtGui import QAction, QColor, QIcon, QImage, QPixmap
from qtpy.QtWidgets import QListWidget, QListWidgetItem, QMenu

from pdftranslator.utils.shared import PAGELIST_THUMBNAIL_SIZE


class ThumbThread(QThread):
    thumb_ready = Signal(int, QImage)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pdf_path = ''
        self.cache = None
        self._abort = False

    def setup(self, pdf_path: str, cache=None) -> None:
        self.pdf_path = pdf_path
        self.cache = cache
        self._abort = False

    def abort(self) -> None:
        self._abort = True

    def run(self) -> None:
        if self.cache is not None:   # thumbnails from the PDF cache; missing ones come as pages get extracted
            for i in range(self.cache.info.get('page_count', 0)):
                if self._abort:
                    return
                p = self.cache.thumb_jpg(i)
                if i not in self.cache.stale and osp.exists(p):
                    img = QImage(p)
                    if not img.isNull():
                        self.thumb_ready.emit(i, img)
            return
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
    run_page_requested = Signal(int)       # right click > Run only this page
    remove_page_requested = Signal(int)    # right click > Remove page
    restore_page_requested = Signal(int)   # right click > Restore page

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('PageListView')
        self.setIconSize(QSize(PAGELIST_THUMBNAIL_SIZE, PAGELIST_THUMBNAIL_SIZE))
        self.setMinimumWidth(150)
        self.setMaximumWidth(320)
        self.cache = None
        self.thumbs = ThumbThread(self)
        self.thumbs.thumb_ready.connect(self.on_thumb)
        self.currentRowChanged.connect(self._row_changed)
        self.removed = set()
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)

    def _context_menu(self, pos) -> None:
        it = self.itemAt(pos)
        if it is None:
            return
        idx = int(it.data(Qt.ItemDataRole.UserRole))
        m = QMenu(self)
        run = QAction(self.tr('Run only this page'), m)
        run.triggered.connect(lambda: self.run_page_requested.emit(idx))
        run.setEnabled(idx not in self.removed)
        m.addAction(run)
        m.addSeparator()
        if idx in self.removed:
            a = QAction(self.tr('Restore page'), m)
            a.triggered.connect(lambda: self.restore_page_requested.emit(idx))
        else:
            a = QAction(self.tr('Remove page'), m)
            a.triggered.connect(lambda: self.remove_page_requested.emit(idx))
        m.addAction(a)
        m.exec(self.viewport().mapToGlobal(pos))

    def set_removed(self, idx: int, removed: bool) -> None:
        (self.removed.add if removed else self.removed.discard)(idx)
        it = self.item(idx)
        if it is None:
            return
        f = it.font()
        f.setStrikeOut(removed)
        it.setFont(f)
        it.setForeground(QColor(128, 128, 128) if removed else self.palette().text().color())
        it.setToolTip(self.tr('Removed: not translated and left out of the output PDF (right click > Restore page)')
                      if removed else '')

    def load(self, pdf_path: str, page_count: int, cache=None) -> None:
        self.cache = cache
        if self.thumbs.isRunning():
            self.thumbs.abort()
            self.thumbs.wait(5000)
        self.blockSignals(True)
        self.clear()
        self.removed = set()
        for i in range(page_count):
            it = QListWidgetItem(self.tr('Page {}').format(i + 1))
            it.setData(Qt.ItemDataRole.UserRole, i)
            self.addItem(it)
        self.blockSignals(False)
        self.thumbs.setup(pdf_path, cache)
        self.thumbs.start()

    def thumb_from_cache(self, idx: int) -> None:
        if self.cache is None:
            return
        img = QImage(self.cache.thumb_jpg(idx))
        if not img.isNull():
            self.on_thumb(idx, img)

    def on_thumb(self, idx: int, img: QImage) -> None:
        it = self.item(idx)
        if it is not None:
            it.setIcon(QIcon(QPixmap.fromImage(img)))

    def set_page_status(self, idx: int, n_blocks: int, n_caution: int, finished: int) -> None:
        it = self.item(idx)
        if it is None:
            return
        txt = self.tr('Page {}').format(idx + 1)
        if idx in self.removed:
            txt += self.tr(' (removed)')
        elif n_blocks:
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
