"""Main window (BT ``ui/mainwindow.py``): title bar, left bar, page list, canvas, text panel,
bottom bar with module selectors; pipeline/render/QC in worker threads; undo/redo of block
edits; project JSON saved next to the PDF."""
from __future__ import annotations

import copy
import os
import os.path as osp
from typing import Dict, List, Optional

from qtpy.QtCore import Qt, QTimer, QUrl
from qtpy.QtGui import QDesktopServices, QGuiApplication, QIcon, QPixmap, QUndoCommand, QUndoStack
from qtpy.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout, QInputDialog, QMessageBox, QSplitter,
                            QVBoxLayout, QWidget)

from pdftranslator.modules import merge_module_config
from pdftranslator.pipeline import RunOptions, fit_page_blocks
from pdftranslator.utils import shared
from pdftranslator.utils.config import pcfg
from pdftranslator.utils.logger import logger as LOGGER
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans, RunStatus
from pdftranslator.utils.textblock import PdfTextBlock, sort_blocks

from .canvas import Canvas
from .configpanel import ConfigPanel
from .mainwindowbars import BottomBar, LeftBar, TitleBar
from .misc import ndarray2pixmap, parse_stylesheet
from .module_manager import ModuleManager
from .pagelist import PageListView
from .run_dialog import RunPipelineDialog
from .textpanel import TextPanel

try:
    from .framelesswindow import FramelessWindow
    _BASE = FramelessWindow
except Exception as _e:  # pywin32 / platform helpers missing: native window frame
    LOGGER.warning(f'Frameless window unavailable ({_e}); using a native frame.')
    _BASE = QWidget


class PageStateCommand(QUndoCommand):
    """Undo unit: whole-page block list + image placements before/after (pages hold tens of
    blocks, so a snapshot is cheap and covers add/delete/edit/refit uniformly)."""

    def __init__(self, win: 'MainWindow', page_idx: int, before: Dict, after: Dict, text: str):
        super().__init__(text)
        self.win, self.page_idx, self.before, self.after = win, page_idx, before, after
        self._first = True

    def redo(self) -> None:
        if self._first:  # state already applied when pushed
            self._first = False
            return
        self.win.restore_page_state(self.page_idx, self.after)

    def undo(self) -> None:
        self.win.restore_page_state(self.page_idx, self.before)


PREVIEW_MIN_RATIO = 0.6   # share of the splitter width the page preview keeps


class MainWindow(_BASE):
    def __init__(self, app: QApplication, open_path: str = '') -> None:
        super().__init__()
        self.app = app
        self.proj = ProjPdfTrans()
        self.cur_page = -1
        self.dirty = False
        self.view_translated = False
        self._pixmap_cache: Dict = {}
        self.undo = QUndoStack(self)
        self.mm = ModuleManager()
        merge_module_config(pcfg.module)
        self.resetStyleSheet()
        self.setupUi()
        self.setupThreads()
        self.setWindowTitle('PDF Translator')
        self.setWindowIcon(QIcon(shared.ICON_PATH))
        self.setAcceptDrops(True)
        if open_path and osp.isfile(open_path):
            QTimer.singleShot(0, lambda: self.open_pdf(open_path))
        elif pcfg.reopen_last_project and pcfg.recent_proj_list and osp.isfile(pcfg.recent_proj_list[0]):
            QTimer.singleShot(0, lambda: self.open_pdf(pcfg.recent_proj_list[0]))
        if pcfg.update.check_on_startup and not os.environ.get('PDFTRANS_NO_UPDATE_CHECK'):
            QTimer.singleShot(3000, self._startup_update_check)

    # ---- setup -----------------------------------------------------------------
    def resetStyleSheet(self) -> None:
        sheet = parse_stylesheet('eva-dark' if pcfg.darkmode else 'eva-light')
        if self.styleSheet() != sheet:
            self.setStyleSheet(sheet)

    def setupUi(self) -> None:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.setMinimumWidth(min(900, screen.width() // 2))
        self.resize(int(screen.width() * 0.8), int(screen.height() * 0.85))

        self.titleBar = TitleBar(self)
        self.titleBar.closebtn_clicked.connect(self.close)
        self.leftBar = LeftBar(self)
        self.bottomBar = BottomBar(self)
        self.pageList = PageListView()
        self.canvas = Canvas(self)
        self.textPanel = TextPanel()
        self.configPanel = ConfigPanel(self)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName('ComicTransSplitter')
        self.splitter.setHandleWidth(5)
        # the text panel scrolls instead of claiming its full minimum width (long labels):
        # the page preview keeps at least PREVIEW_MIN_RATIO of the width
        from qtpy.QtWidgets import QFrame, QScrollArea
        self.textScroll = QScrollArea()
        self.textScroll.setWidget(self.textPanel)
        self.textScroll.setWidgetResizable(True)
        self.textScroll.setFrameShape(QFrame.Shape.NoFrame)
        self.textScroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.textScroll.setMinimumWidth(220)
        self.canvas.view.setMinimumWidth(320)
        self.splitter.addWidget(self.pageList)
        self.splitter.addWidget(self.canvas.view)
        self.splitter.addWidget(self.textScroll)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        for k in range(3):
            self.splitter.setCollapsible(k, k != 1)
        self.splitter.splitterMoved.connect(lambda *_: self._balance_splitter())

        h = QHBoxLayout()
        h.addWidget(self.leftBar)
        h.addWidget(self.splitter)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        v = QVBoxLayout(self)
        v.addWidget(self.titleBar)
        v.addLayout(h)
        v.addWidget(self.bottomBar)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        lb, tb = self.leftBar, self.titleBar
        lb.set_recent(pcfg.recent_proj_list)
        lb.actionOpen.triggered.connect(self.on_open_dialog)
        lb.open_pdf.connect(self.open_pdf)
        lb.actionSave.triggered.connect(self.save_project)
        lb.actionRender.triggered.connect(lambda: self.on_render(None))
        lb.actionRenderPages.triggered.connect(lambda: self.on_render([self.cur_page]))
        lb.actionRestoreBackup.triggered.connect(self.on_restore_backup)
        lb.actionOpenOutput.triggered.connect(self.on_open_output_dir)
        lb.showPageListLabel.toggled.connect(self.pageList.setVisible)
        lb.configChecked.connect(lambda: self.configPanel.show_module('textdetector'))
        lb.run_clicked.connect(self.on_run_clicked)

        tb.undoAction.triggered.connect(self.undo.undo)
        tb.redoAction.triggered.connect(self.undo.redo)
        tb.deleteAction.triggered.connect(lambda: self.delete_blocks(self.canvas.selected_ids()))
        tb.selectAllAction.triggered.connect(self._select_all)
        tb.darkModeAction.triggered.connect(self.on_darkmode)
        tb.viewTranslatedAction.toggled.connect(self.on_view_translated)
        tb.showBoxesAction.toggled.connect(self.canvas.set_show_blocks)
        tb.zoomInAction.triggered.connect(lambda: self.canvas.view.zoom_by(1.2))
        tb.zoomOutAction.triggered.connect(lambda: self.canvas.view.zoom_by(1 / 1.2))
        tb.fitWidthAction.triggered.connect(self.canvas.view.fit_width)
        tb.fitPageAction.triggered.connect(self.canvas.view.fit_page)
        tb.prevPageAction.triggered.connect(lambda: self.go_to_page(self.cur_page - 1))
        tb.nextPageAction.triggered.connect(lambda: self.go_to_page(self.cur_page + 1))
        tb.qcPageAction.triggered.connect(lambda: self.on_quality_check([self.cur_page]))
        tb.qcAllAction.triggered.connect(lambda: self.on_quality_check(None))
        tb.refitPageAction.triggered.connect(self.on_refit_page)
        tb.translatePageAction.triggered.connect(self.on_translate_page)
        for a in (tb.undoAction, tb.redoAction, tb.deleteAction, tb.prevPageAction, tb.nextPageAction,
                  tb.zoomInAction, tb.zoomOutAction, tb.fitWidthAction, tb.fitPageAction,
                  tb.viewTranslatedAction, tb.showBoxesAction, lb.actionOpen, lb.actionSave, lb.actionRender):
            self.addAction(a)  # shortcuts work while menus are closed

        for s in self.bottomBar.selectors.values():
            s.changed.connect(self.on_module_changed)
            s.params_clicked.connect(self.configPanel.show_module)
        self.configPanel.module_changed.connect(lambda *_: self.bottomBar.sync())
        self.configPanel.theme_changed.connect(self.on_theme_from_settings)
        self.configPanel.free_vram_requested.connect(self.on_free_vram)
        self.configPanel.cache_dir_changed.connect(self.on_cache_dir_changed)
        self.configPanel.check_update_requested.connect(self.on_check_update)
        for s in self.bottomBar.selectors.values():
            s.languages_changed.connect(lambda: (self.configPanel.sync(), pcfg.save()))
        bb = self.bottomBar
        bb.textblock_mode_changed.connect(self.on_textblock_mode)
        bb.show_boxes_changed.connect(tb.showBoxesAction.setChecked)
        tb.showBoxesAction.toggled.connect(bb.textblockChecker.setChecked)
        bb.layers_changed.connect(self.on_layers_changed)
        for s in bb.selectors.values():
            s.step_toggled.connect(lambda *_: pcfg.save())
        self.bottomBar.stop_clicked.connect(self.mm.stop_all)

        self.pageList.page_selected.connect(self.go_to_page)
        self.pageList.run_page_requested.connect(lambda i: self.on_run_clicked((i, i)))
        self.pageList.remove_page_requested.connect(self.on_remove_page)
        self.pageList.restore_page_requested.connect(lambda i: self.set_page_removed(i, False))
        self.canvas.block_selected.connect(self.on_block_selected)
        self.canvas.block_geometry_edited.connect(self.on_block_geometry)
        self.canvas.new_block_drawn.connect(self.on_new_block)
        self.canvas.delete_requested.connect(self.delete_blocks)
        self.canvas.zoom_changed.connect(lambda s: self.bottomBar.zoomLabel.setText(f'{s * 100:.0f}%'))
        tp = self.textPanel
        tp.apply_requested.connect(self.on_apply_block)
        tp.refit_requested.connect(self.on_refit_block)
        tp.restore_requested.connect(self.on_restore_block)
        tp.translate_requested.connect(self.on_translate_block)
        tp.ocr_requested.connect(self.on_ocr_block)
        tp.delete_requested.connect(lambda bid: self.delete_blocks([bid]))
        self.undo.cleanChanged.connect(lambda clean: self.set_dirty(not clean))

    def setupThreads(self) -> None:
        from .cache_thread import CacheThread
        self.cacheThread = CacheThread(self)
        self.cacheThread.page_ready.connect(self.on_cache_page_ready)
        self.cacheThread.failed.connect(lambda m: LOGGER.warning(f'PDF cache: {m}'))
        rt = self.mm.run_thread
        rt.progress.connect(self.on_pipeline_progress)
        rt.page_finished.connect(self.on_pipeline_page_done)
        rt.finished_run.connect(self.on_pipeline_finished)
        rt.failed.connect(self.on_worker_failed)
        self.mm.render_thread.progress.connect(lambda i: self.bottomBar.set_busy(self.tr('Rendering page {}').format(i + 1)))
        self.mm.render_thread.rendered.connect(self.on_rendered)
        self.mm.render_thread.failed.connect(self.on_worker_failed)
        self.mm.qc_thread.checked.connect(self.on_qc_done)
        self.mm.qc_thread.failed.connect(self.on_worker_failed)

    # ---- project ---------------------------------------------------------------
    def has_project(self) -> bool:
        return not self.proj.is_empty()

    def on_open_dialog(self) -> None:
        start = osp.dirname(pcfg.recent_proj_list[0]) if pcfg.recent_proj_list else ''
        p, _ = QFileDialog.getOpenFileName(self, self.tr('Open PDF'), start, 'PDF (*.pdf)')
        if p:
            self.open_pdf(p)

    def open_pdf(self, path: str) -> None:
        if self.mm.busy():
            QMessageBox.information(self, 'PDF Translator', self.tr('Stop the running task first.'))
            return
        if not self.maybe_save():
            return
        try:
            proj = ProjPdfTrans().load(path, pcfg.pdf.raster_dpi, use_cache=pcfg.cache.enabled,
                                       cache_root=pcfg.cache.dir or None)
        except Exception as e:
            LOGGER.exception('open failed')
            QMessageBox.critical(self, 'PDF Translator', self.tr('Cannot open {}:\n{}').format(path, e))
            return
        if self.has_project() and self.proj.doc is not None:
            self.proj.doc.close()
        self.proj = proj
        self.mm.set_project(proj)
        self.undo.clear()
        self._pixmap_cache.clear()
        self.set_dirty(False)
        path = proj.pdf_path
        pcfg.recent_proj_list = [path] + [p for p in pcfg.recent_proj_list if p != path]
        pcfg.recent_proj_list = pcfg.recent_proj_list[:14]
        self.leftBar.set_recent(pcfg.recent_proj_list)
        pcfg.save()
        self.titleBar.setTitleContent(proj_name=osp.basename(path))
        start = min(max(0, proj.current_page), proj.page_count - 1)
        self.pageList.load(path, proj.page_count, proj.cache)
        self.configPanel.general.keep_dirs = [proj.cache.dir] if proj.cache is not None else []
        self.cacheThread.start_for(proj.cache, first=[start] + list(range(start + 1, min(proj.page_count, start + 6))),
                                   workers=pcfg.cache.workers)
        self.cur_page = -1
        self.go_to_page(start)
        self.refresh_page_list()
        QTimer.singleShot(0, self.canvas.view.fit_width)
        if proj.sha_mismatch:
            QMessageBox.warning(self, 'PDF Translator', self.tr(
                'The PDF changed since this project was saved. Boxes may not match the pages.'))

    def save_project(self) -> bool:
        if not self.has_project():
            return True
        try:
            self.textPanel.emit_apply()
            self.proj.current_page = max(0, self.cur_page)
            self.proj.save(backup=True, backup_keep=pcfg.project.backup_keep)
        except Exception as e:
            LOGGER.exception('save failed')
            QMessageBox.critical(self, 'PDF Translator', self.tr('Save failed: {}').format(e))
            return False
        self.undo.setClean()
        self.set_dirty(False)
        return True

    def maybe_save(self) -> bool:
        if not self.has_project() or not self.dirty:
            return True
        r = QMessageBox.question(self, 'PDF Translator', self.tr('Save changes to the project?'),
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
                                 QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Cancel:
            return False
        if r == QMessageBox.StandardButton.Save:
            return self.save_project()
        return True

    def set_dirty(self, dirty: bool) -> None:
        self.dirty = dirty
        self.titleBar.setTitleContent(save_state=self.tr('unsaved') if dirty else '')

    def on_restore_backup(self) -> None:
        if not self.has_project():
            return
        backups = self.proj.list_backups()
        if not backups:
            QMessageBox.information(self, 'PDF Translator', self.tr('No backup yet.'))
            return
        names = [osp.basename(b) for b in reversed(backups)]
        name, ok = QInputDialog.getItem(self, self.tr('Restore backup'), self.tr('Backup (newest first)'), names, 0, False)
        if not ok:
            return
        path = [b for b in backups if osp.basename(b) == name][0]
        self.proj.restore_backup(path)
        self.undo.clear()
        self._pixmap_cache.clear()
        self.go_to_page(min(self.cur_page, self.proj.page_count - 1), force=True)
        self.refresh_page_list()

    # ---- page display ---------------------------------------------------------------
    def page_pixmap(self, i: int):
        key = (i, self.view_translated)
        pm = self._pixmap_cache.get(key)
        if pm is None:
            page = self.proj.page(i)
            dpi = page.raster_dpi
            if self.view_translated:
                from pdftranslator.pdf.renderer import render_page_preview
                with self.proj.lock:
                    arr = render_page_preview(self.proj, i, dpi, pcfg.pdf.default_font_path)
            else:
                from .cache_thread import cached_page_path
                jpg = cached_page_path(self.proj, i)
                pm = QPixmap(jpg) if jpg else None
                arr = None if pm is not None and not pm.isNull() else self.proj.doc.render_page(i, dpi)
            if arr is not None:
                pm = ndarray2pixmap(arr)
            if len(self._pixmap_cache) > 12:
                self._pixmap_cache.pop(next(iter(self._pixmap_cache)))
            self._pixmap_cache[key] = pm
        return pm

    def rebuild_layers(self) -> None:
        """Live preview layers (inpainted images, masks, translations) of the current page;
        hidden while the real PDF render is shown."""
        lay = self.canvas.layers
        if not self.has_project() or self.view_translated:
            lay.clear()
            return
        i = self.cur_page
        key = ('img', i)
        img = self._pixmap_cache.get(key)
        if img is None:
            pm = self._pixmap_cache.get((i, False))
            img = pm.toImage() if pm is not None else None
            if img is not None:
                self._pixmap_cache[key] = img
        with self.proj.lock:
            lay.rebuild(self.proj, i, img, self.proj.page(i).raster_dpi, pcfg.pdf.default_font_path)

    def invalidate_preview(self, i: int) -> None:
        self._pixmap_cache.pop((i, True), None)

    def go_to_page(self, i: int, force: bool = False) -> None:
        if not self.has_project() or i < 0 or i >= self.proj.page_count:
            return
        if i == self.cur_page and not force:
            return
        if self.cur_page >= 0 and i != self.cur_page:
            self.textPanel.emit_apply()
        self.cur_page = i
        self.proj.current_page = i
        page = self.proj.page(i)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.canvas.set_page(self.page_pixmap(i), page.raster_dpi, page.size_pt, page.rotation)
        except Exception as e:
            LOGGER.exception('page render failed')
            QMessageBox.critical(self, 'PDF Translator', str(e))
        finally:
            QApplication.restoreOverrideCursor()
        self.canvas.set_blocks(page.blocks, keep_selection=False)
        self.rebuild_layers()
        self.pageList.set_current(i)
        self.titleBar.setTitleContent(page_name=self.tr('Page {}/{}').format(i + 1, self.proj.page_count))

    def refresh_page(self, keep_selection: bool = True) -> None:
        if not self.has_project():
            return
        page = self.proj.page(self.cur_page)
        if self.view_translated:
            self.invalidate_preview(self.cur_page)
            self.canvas.set_page(self.page_pixmap(self.cur_page), page.raster_dpi, page.size_pt, page.rotation)
        self.canvas.set_blocks(page.blocks, keep_selection=keep_selection)
        self.rebuild_layers()
        self.refresh_page_list([self.cur_page])

    def on_remove_page(self, i: int) -> None:
        """Page list > Remove page: confirm (unless "don't ask again" was ticked), then leave
        the page out of the pipeline and the output PDF. The source PDF is not changed."""
        if not self.has_project():
            return
        if not pcfg.dont_ask.get('remove_page'):
            box = QMessageBox(QMessageBox.Icon.Question, self.tr('Remove page'),
                              self.tr('Remove page {} from the translation?\n\nIt will not be translated and is left '
                                      'out of the output PDF. The original PDF is not changed; right click the page '
                                      'and choose Restore page to bring it back.').format(i + 1),
                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self)
            cb = QCheckBox(self.tr("Don't ask again"))
            box.setCheckBox(cb)
            if box.exec() != QMessageBox.StandardButton.Yes:
                return
            if cb.isChecked():
                pcfg.dont_ask['remove_page'] = True
                pcfg.save()
        self.set_page_removed(i, True)

    def set_page_removed(self, i: int, removed: bool) -> None:
        if not self.has_project():
            return
        self.proj.set_removed(i, removed)
        self.pageList.set_removed(i, removed)
        self.refresh_page_list([i])
        self.set_dirty(True)

    def refresh_page_list(self, pages: Optional[List[int]] = None) -> None:
        for i in (pages if pages is not None else range(self.proj.page_count)):
            p = self.proj.page(i)
            if pages is None:
                self.pageList.set_removed(i, p.removed)
            self.pageList.set_page_status(i, len(p.blocks), sum(1 for b in p.blocks if b.caution), p.finish_code)

    def on_view_translated(self, on: bool) -> None:
        self.view_translated = on
        if self.has_project():
            self.invalidate_preview(self.cur_page)
            self.go_to_page(self.cur_page, force=True)

    def _balance_splitter(self) -> None:
        """Keep the page preview at >= PREVIEW_MIN_RATIO of the splitter (page list and text
        panel give way), with or without an open PDF."""
        sp = self.splitter
        sizes = sp.sizes()
        total = sum(sizes)
        if total <= 0 or len(sizes) != 3:
            return
        need = int(total * PREVIEW_MIN_RATIO)
        if sizes[1] >= need:
            return
        lack = need - sizes[1]
        side = sizes[0] + sizes[2]
        if side <= 0:
            return
        a = min(sizes[0], round(lack * sizes[0] / side))
        b = min(sizes[2], lack - a)
        sp.setSizes([sizes[0] - a, need, sizes[2] - b])

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        QTimer.singleShot(0, self._balance_splitter)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        QTimer.singleShot(0, self._balance_splitter)

    def on_layers_changed(self) -> None:
        bb = self.bottomBar
        self.canvas.layers.set_visible(text=bb.showTransBtn.isChecked(), inpaint=bb.showInpaintBtn.isChecked(),
                                       mask=bb.showMaskBtn.isChecked())

    def on_cache_page_ready(self, i: int) -> None:
        self.pageList.thumb_from_cache(i)

    def on_darkmode(self) -> None:
        pcfg.darkmode = self.titleBar.darkModeAction.isChecked()
        self.resetStyleSheet()
        self.configPanel.general.sync_theme()
        pcfg.save()

    def on_theme_from_settings(self) -> None:
        self.titleBar.darkModeAction.setChecked(pcfg.darkmode)
        self.resetStyleSheet()
        pcfg.save()

    def on_free_vram(self) -> None:
        n = self.mm.free_vram()
        msg = (self.tr('Stop the running task first.') if n < 0 else
               self.tr('Unloaded {} model(s).').format(n) if n else self.tr('No model was loaded.'))
        self.bottomBar.set_idle(msg)
        QMessageBox.information(self.configPanel if self.configPanel.isVisible() else self, 'PDF Translator', msg)

    def on_cache_dir_changed(self, old: str, new: str) -> None:
        """Settings > General > Cache folder changed: move the existing caches there, and
        reopen the open PDF so its inpainted images are found in the new place."""
        from pdftranslator.pdf.cache import move_cache
        reopen = self.proj.pdf_path if self.has_project() else ''
        if reopen:
            if self.mm.busy():
                QMessageBox.information(self, 'PDF Translator', self.tr(
                    'The cache folder changes when the running task is over and the PDF is opened again.'))
                return
            if self.dirty and self.maybe_save() is False:
                return
            self.cacheThread.stop()
            self.cacheThread.wait(10000)
        n = move_cache(old, new)
        LOGGER.info(f'Cache folder {old} -> {new}: {n} PDF cache(s) moved')
        if reopen:
            self.set_dirty(False)
            self.undo.setClean()
            self.open_pdf(reopen)
        self.configPanel.general.refresh_cache_size()

    def on_check_update(self) -> None:
        from .update_dialog import UpdateDialog
        parent = self.configPanel if self.configPanel.isVisible() else self
        dlg = UpdateDialog(parent)
        dlg.exec()
        dlg.deleteLater()

    def _startup_update_check(self) -> None:
        from pdftranslator.utils import updater
        from .configpanel import run_bg

        def done(info):
            if isinstance(info, Exception) or not info.available or info.error:
                return
            self.bottomBar.set_idle(self.tr('Update available: {} (Settings > General > Check for updates)')
                                    .format(info.latest))
            self._update_info = info
        run_bg(lambda: updater.check(pcfg.update.fork, pcfg.update.branch), done)

    def on_textblock_mode(self, on: bool) -> None:
        self.canvas.draw_mode = on

    def _select_all(self) -> None:
        for it in self.canvas.items_by_id.values():
            it.setSelected(True)

    # ---- block editing (undoable) ---------------------------------------------------
    def page_state(self, i: int) -> Dict:
        p = self.proj.page(i)
        return {'blocks': [b.to_dict() for b in p.blocks], 'images': copy.deepcopy(p.images),
                'finish_code': p.finish_code}

    def restore_page_state(self, i: int, st: Dict) -> None:
        with self.proj.lock:
            p = self.proj.page(i)
            p.blocks = [PdfTextBlock.from_dict(d) for d in st['blocks']]
            p.images = copy.deepcopy(st['images'])
            p.finish_code = st['finish_code']
        self.invalidate_preview(i)
        if i != self.cur_page:
            self.go_to_page(i)
        self.refresh_page()
        self.on_block_selected(self.canvas.selected_ids()[0] if len(self.canvas.selected_ids()) == 1 else '')

    def edit_page(self, text: str, fn) -> None:
        """Run ``fn(page)`` as one undoable step on the current page."""
        if not self.has_project() or self.mm.run_thread.isRunning():
            return
        i = self.cur_page
        before = self.page_state(i)
        with self.proj.lock:
            fn(self.proj.page(i))
        after = self.page_state(i)
        if after == before:
            return
        self.undo.push(PageStateCommand(self, i, before, after, text))
        self.refresh_page()
        self.on_block_selected(self.canvas.selected_ids()[0] if len(self.canvas.selected_ids()) == 1 else '')

    def _block(self, bid: str) -> Optional[PdfTextBlock]:
        return self.proj.page(self.cur_page).block_by_id(bid) if self.has_project() else None

    def on_block_selected(self, bid: str) -> None:
        blk = self._block(bid) if bid else None
        idx = self.proj.page(self.cur_page).blocks.index(blk) if blk is not None else -1
        self.textPanel.set_block(blk, idx)

    def on_block_geometry(self, bid: str, xyxy: list) -> None:
        def fn(page):
            b = page.block_by_id(bid)
            if b is not None:
                b.xyxy = list(xyxy)
                b.fit_state = 'manual'
        self.edit_page(self.tr('Move/resize box'), fn)

    def on_apply_block(self, bid: str, changes: Dict) -> None:
        relayout = {'translation', 'font_size', 'line_spacing', 'letter_spacing', 'align', 'direction',
                    'font_file', 'bold', 'italic', 'markup'}

        def fn(page):
            b = page.block_by_id(bid)
            if b is None:
                return
            if 'text' in changes:   # a line edited by hand loses its inline styles
                for i, ln in enumerate(b.lines):
                    old = b.text[i] if i < len(b.text) else None
                    new = changes['text'][i] if i < len(changes['text']) else None
                    if old != new:
                        ln.styles = []
            for k, v in changes.items():
                setattr(b, k, v)
            if 'text' in changes:
                b.normalize_lines()
            if relayout & set(changes) and not b.locked and b.translation.strip():
                if b.fit_state != 'manual':
                    b.fit_state = 'none'
                fit_page_blocks(self.proj, self.cur_page, only_ids={bid}, refit_manual=True)
        self.edit_page(self.tr('Edit box'), fn)
        b = self._block(bid)
        if 'keep_original' in changes and b is not None and b.source in ('image', 'pdf_hidden') and b.image_ref:
            # the inpainted copy of the image must now include / leave out this box's text
            self._run_inline(self.tr('Inpaint page'), lambda page: self.mm.modules.get('inpainter').inpaint_page(
                self.proj, self.cur_page))

    def on_refit_block(self, bid: str) -> None:
        self.edit_page(self.tr('Refit box'), lambda page: fit_page_blocks(self.proj, self.cur_page, only_ids={bid}, refit_manual=True))

    def on_refit_page(self) -> None:
        self.edit_page(self.tr('Refit page'), lambda page: fit_page_blocks(self.proj, self.cur_page))

    def on_restore_block(self, bid: str) -> None:
        def fn(page):
            b = page.block_by_id(bid)
            if b is not None and b.orig_xyxy:
                b.xyxy = list(b.orig_xyxy)
                b.fit_state = 'none'
                b.caution = None
        self.edit_page(self.tr('Restore box'), fn)

    def delete_blocks(self, ids: List[str]) -> None:
        ids = set(ids)
        if not ids:
            return

        def fn(page):
            page.blocks = [b for b in page.blocks if b.id not in ids or b.locked]
        self.edit_page(self.tr('Delete boxes'), fn)

    def on_new_block(self, xyxy: list) -> None:
        from pdftranslator.pdf.textlayer import extract_lines, lines_to_block
        i = self.cur_page
        images = self.proj.doc.images(i)
        cx, cy = (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2
        lines = [l for l in extract_lines(self.proj.doc.page(i), images)
                 if xyxy[0] <= l.cx <= xyxy[2] and xyxy[1] <= l.cy <= xyxy[3]]
        blk = None
        for hidden in (False, True):
            part = sorted([l for l in lines if l.hidden == hidden], key=lambda l: (l.baseline, l.bbox[0]))
            if part:
                blk = lines_to_block(part, images, i, 'manual', pcfg.layout.default_line_spacing)
                break
        if blk is None:
            rot = int(self.proj.doc.page(i).rotation or 0)   # drawn on the displayed page: upright there
            short = (xyxy[3] - xyxy[1]) if rot in (0, 180) else (xyxy[2] - xyxy[0])
            blk = PdfTextBlock(xyxy=list(xyxy), source='image', det_model='manual', angle=rot,
                               line_spacing=pcfg.layout.default_line_spacing,
                               font_size=max(6.0, round(short * 0.7, 1)))
            for im in self.proj.page(i).images:
                b = im['bbox']
                if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                    blk.image_ref = {'page': i, 'xref': im['xref'], 'occurrence': im.get('occurrence', 0)}
                    break
        blk.xyxy = list(xyxy)
        blk.orig_xyxy = list(xyxy)
        new_id = blk.id

        def fn(page):
            page.blocks = sort_blocks(page.blocks + [blk])
        self.edit_page(self.tr('New box'), fn)
        self.canvas.select_block(new_id)

    # ---- single-box module calls (short; run inline with a busy cursor like BT's blk trans) ----
    def _run_inline(self, text: str, fn) -> None:
        if self.mm.busy():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.edit_page(text, fn)
        except Exception as e:
            LOGGER.exception(text)
            QMessageBox.critical(self, 'PDF Translator', f'{text}: {e}')
        finally:
            QApplication.restoreOverrideCursor()

    def on_translate_block(self, bid: str) -> None:
        def fn(page):
            b = page.block_by_id(bid)
            if b is None:
                return
            self.mm.modules.get('translator').translate_blocks([b], proj=self.proj, page_idx=self.cur_page)
            fit_page_blocks(self.proj, self.cur_page, only_ids={bid}, refit_manual=True)
        self._run_inline(self.tr('Translate box'), fn)

    def on_translate_page(self) -> None:
        def fn(page):
            self.mm.modules.get('translator').translate_blocks(page.blocks, proj=self.proj, page_idx=self.cur_page)
            fit_page_blocks(self.proj, self.cur_page)
        self._run_inline(self.tr('Translate page'), fn)

    def on_ocr_block(self, bid: str) -> None:
        res = {}

        def fn(page):
            b = page.block_by_id(bid)
            if b is not None:
                before = list(b.text)
                kept = (list(b.text), copy.deepcopy(b.lines), list(b.xyxy), b.font_size, b.line_spacing)
                ocr = self.mm.modules.get('ocr')
                ocr.ocr_page(self.proj, self.cur_page, [b])
                empty = not b.has_text()
                if empty and b.source == 'pdf_hidden':   # as the pipeline: keep the layer text
                    b.text, b.lines, b.xyxy, b.font_size, b.line_spacing = kept
                res.update(name=ocr.name, same=list(b.text) == before, empty=empty)
        self._run_inline(self.tr('OCR box'), fn)
        if res:   # a read that changes nothing looked like a dead button
            self.bottomBar.set_idle(
                self.tr('OCR box ({}): read nothing, text kept').format(res['name']) if res['empty']
                else self.tr('OCR box ({}): same text as before').format(res['name']) if res['same']
                else self.tr('OCR box ({}): text updated').format(res['name']))

    # ---- modules / pipeline -------------------------------------------------------------
    def on_module_changed(self, module_type: str, key: str) -> None:
        self.configPanel.sync()
        pcfg.save()

    def on_run_clicked(self, page_range=None) -> None:
        """Open the Run dialog; ``page_range`` (0-based, inclusive) presets the pages, e.g.
        ``(i, i)`` from the page list's "Run only this page"."""
        if not self.has_project():
            self.on_open_dialog()
            return
        if self.mm.busy():
            return
        self.textPanel.emit_apply()
        dlg = RunPipelineDialog(self.proj.page_count, self.cur_page, self, proj=self.proj,
                                page_range=page_range if isinstance(page_range, tuple) else None,
                                open_module_settings=self._module_settings_modal)
        try:
            if dlg.exec() and dlg.result_opts is not None:
                self.bottomBar.sync()
                self.configPanel.sync()
                self.start_pipeline(dlg.result_opts)
            else:
                self.bottomBar.sync()
        finally:
            dlg.deleteLater()

    def _module_settings_modal(self, module_type: str) -> None:
        """Module settings opened from a modal dialog (the Run dialog): run the panel modal
        on top of it, then give it back its normal non-modal behaviour."""
        p = self.configPanel
        p.show_module(module_type)
        p.exec()
        p.setModal(False)

    def start_pipeline(self, opts: RunOptions) -> None:
        # snapshot the pages so the whole run is one undo step per page
        pages = opts.pages if opts.pages is not None else list(range(self.proj.page_count))
        self._run_before = {i: self.page_state(i) for i in pages}
        self.bottomBar.set_busy(self.tr('Starting...'), 0, len(pages))
        self.canvas.view.setEnabled(False)
        self.textPanel.setEnabled(False)
        self.mm.run(opts)

    def on_pipeline_progress(self, page: int, step: str, done: int, total: int) -> None:
        self.bottomBar.set_busy(self.tr('Page {}: {}').format(page + 1, step), done, total)

    def on_pipeline_page_done(self, i: int) -> None:
        before = self._run_before.get(i)
        if before is not None:
            after = self.page_state(i)
            if after != before:
                self.undo.push(PageStateCommand(self, i, before, after, self.tr('Pipeline page {}').format(i + 1)))
        self.invalidate_preview(i)
        self.refresh_page_list([i])
        if i == self.cur_page:
            self.refresh_page(keep_selection=False)

    def on_pipeline_finished(self, res: Dict) -> None:
        self.canvas.view.setEnabled(True)
        self.textPanel.setEnabled(True)
        self._run_before = {}
        errs = res.get('errors') or []
        warns = res.get('warnings') or []
        msg = self.tr('Stopped') if res.get('stopped') else self.tr('Done')
        if errs:
            msg += f' · {len(errs)} error(s)'
        if warns:  # e.g. MinerU failed and the page fell back to the text layer
            msg += f' · {len(warns)} warning(s): {warns[0][2][:120]}'
        self.bottomBar.set_idle(msg)
        self.refresh_page(keep_selection=False)
        self.undo.setClean()  # pipeline saved the JSON after each page
        self.set_dirty(False)
        if errs:
            QMessageBox.warning(self, 'PDF Translator', '\n'.join(f'Page {p + 1} [{s}]: {e}' for p, s, e in errs[:20]))

    def on_worker_failed(self, msg: str) -> None:
        self.canvas.view.setEnabled(True)
        self.textPanel.setEnabled(True)
        self.bottomBar.set_idle(self.tr('Failed'))
        QMessageBox.critical(self, 'PDF Translator', msg)

    def on_render(self, pages: Optional[List[int]]) -> None:
        if not self.has_project() or self.mm.busy():
            return
        self.textPanel.emit_apply()
        self.save_project()
        default = self.proj.output_pdf_path(pcfg.render.output_suffix)
        out, _ = QFileDialog.getSaveFileName(self, self.tr('Render translated PDF'), default, 'PDF (*.pdf)')
        if not out:
            return
        if osp.abspath(out) == osp.abspath(self.proj.pdf_path):
            QMessageBox.warning(self, 'PDF Translator', self.tr('Choose a file other than the source PDF.'))
            return
        self.bottomBar.set_busy(self.tr('Rendering...'))
        self.mm.render(out, pages)

    def on_rendered(self, out: str) -> None:
        self.bottomBar.set_idle(self.tr('Rendered: {}').format(osp.basename(out)))
        self._last_output = out

    def on_open_output_dir(self) -> None:
        if self.has_project():
            QDesktopServices.openUrl(QUrl.fromLocalFile(osp.dirname(self.proj.pdf_path)))

    def on_quality_check(self, pages: Optional[List[int]]) -> None:
        if not self.has_project() or self.mm.busy():
            return
        self.textPanel.emit_apply()
        self.save_project()
        pages = pages if pages is not None else list(range(self.proj.page_count))
        self._qc_before = {i: self.page_state(i) for i in pages}
        self.bottomBar.set_busy(self.tr('Quality check ({})...').format(pcfg.module.qualitychecker))
        self.mm.quality_check(pages)

    def on_qc_done(self, res: Dict) -> None:
        for i, before in getattr(self, '_qc_before', {}).items():
            after = self.page_state(i)
            if after != before:
                self.undo.push(PageStateCommand(self, i, before, after, self.tr('Quality check page {}').format(i + 1)))
                self.invalidate_preview(i)
        self._qc_before = {}
        self.undo.setClean()
        self.refresh_page()
        self.refresh_page_list()
        n_app, n_rej = len(res.get('applied', [])), len(res.get('rejected', []))
        self.bottomBar.set_idle(self.tr('QC: {} applied, {} rejected').format(n_app, n_rej))
        report = '\n'.join(res.get('report', [])[:40])
        if res.get('backup'):
            report += '\n\n' + self.tr('Backup before changes: {}').format(res['backup'])
        QMessageBox.information(self, self.tr('Quality check'), report or self.tr('Nothing to report.'))

    # ---- window events --------------------------------------------------------------
    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith('.pdf') for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        for u in e.mimeData().urls():
            if u.toLocalFile().lower().endswith('.pdf'):
                self.open_pdf(u.toLocalFile())
                break

    def closeEvent(self, e) -> None:
        if self.mm.busy():
            if QMessageBox.question(self, 'PDF Translator', self.tr('A task is running. Stop it and quit?')) != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.mm.stop_all(wait=True)
        if not self.maybe_save():
            e.ignore()
            return
        self.pageList.shutdown()
        self.cacheThread.stop()
        pcfg.save()
        super().closeEvent(e)
