"""Run dialog, laid out like BT's ``RunPipelineDialog``: a frameless rounded surface with
the "Run" title, "Activate Modules" (step toggle + module picker + settings button per
step), "Settings" with "Pages to Run" (start / end, progress of finished pages, dual-handle
range bar), collapsible per-step options, and Continue / Run buttons.

RUN repeats every selected step on the chosen pages; CONTINUE skips steps a page has already
finished."""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

from qtpy.QtCore import QPoint, QRectF, QSize, Qt, Signal
from qtpy.QtGui import QColor, QIcon, QMouseEvent, QPainter, QPen
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFrame, QGraphicsDropShadowEffect,
                            QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSpinBox, QToolButton,
                            QVBoxLayout, QWidget)

from pdftranslator.pipeline import STEP_FLAG, STEPS, RunOptions
from pdftranslator.utils.config import pcfg

from .misc import themed_icon_path
from .module_menu import ModuleMenuButton

STEP_LABELS = {'detect': 'Text Detection', 'ocr': 'OCR', 'inpaint': 'Inpainting', 'translate': 'Translation',
               'fit': 'Fit text into boxes'}
STEP_CFG = {'detect': 'enable_detect', 'ocr': 'enable_ocr', 'inpaint': 'enable_inpaint',
            'translate': 'enable_translate', 'fit': 'enable_fit'}
STEP_MODULE = {'detect': 'textdetector', 'ocr': 'ocr', 'inpaint': 'inpainter', 'translate': 'translator'}
STEP_ICON = {'detect': 'textdetect_activate.svg', 'ocr': 'bottombar_ocr_activate.svg',
             'inpaint': 'drawingtools_inpaint_activate.svg', 'translate': 'bottombar_translate_activate.svg',
             'fit': 'fontfmt_size.svg'}


class PageRangeBar(QWidget):
    """Dual-handle page range bar (BT ``PageProgressRangeBar``): the selected range is
    highlighted, finished pages are drawn as green ticks along the track."""
    range_changed = Signal(int, int)  # 1-based, inclusive

    HANDLE = 7

    def __init__(self, count: int, parent=None):
        super().__init__(parent)
        self.setObjectName('RunPipelinePageRangeProgress')
        self.count = max(1, count)
        self.lo, self.hi = 1, self.count
        self.done: Sequence[bool] = [False] * self.count
        self._drag = None
        self.setMinimumHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

    def set_range(self, lo: int, hi: int, emit: bool = False) -> None:
        lo, hi = sorted((max(1, min(self.count, int(lo))), max(1, min(self.count, int(hi)))))
        if (lo, hi) != (self.lo, self.hi):
            self.lo, self.hi = lo, hi
            self.update()
            if emit:
                self.range_changed.emit(lo, hi)

    def set_done(self, done: Sequence[bool]) -> None:
        self.done = list(done) + [False] * (self.count - len(done))
        self.update()

    def _x(self, page: float) -> float:
        w = self.width() - 2 * self.HANDLE
        return self.HANDLE + (page - 1) / max(1, self.count - 1) * w if self.count > 1 else self.width() / 2

    def _page(self, x: float) -> int:
        w = self.width() - 2 * self.HANDLE
        return int(round((x - self.HANDLE) / max(1, w) * (self.count - 1))) + 1

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        fg = pal.windowText().color()
        cy = self.height() / 2
        track = QColor(fg)
        track.setAlpha(45)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(self.HANDLE, cy - 3, self.width() - 2 * self.HANDLE, 6), 3, 3)
        sel = QColor(30, 147, 229, 110)
        x0, x1 = self._x(self.lo), self._x(self.hi)
        p.setBrush(sel)
        p.drawRoundedRect(QRectF(x0, cy - 3, max(2.0, x1 - x0), 6), 3, 3)
        if any(self.done):
            green = QColor(46, 160, 67)
            p.setPen(QPen(green, max(1.0, min(3.0, (self.width() - 2 * self.HANDLE) / self.count))))
            for i, d in enumerate(self.done):
                if d:
                    x = self._x(i + 1)
                    p.drawLine(int(x), int(cy - 6), int(x), int(cy - 3))
        p.setPen(QPen(QColor(30, 147, 229), 2))
        p.setBrush(pal.base().color())
        for x in (x0, x1):
            p.drawEllipse(QRectF(x - self.HANDLE + 1, cy - self.HANDLE + 1, 2 * self.HANDLE - 2, 2 * self.HANDLE - 2))
        p.end()

    def mousePressEvent(self, e: QMouseEvent) -> None:
        x = e.position().x() if hasattr(e, 'position') else e.x()
        self._drag = 'lo' if abs(x - self._x(self.lo)) <= abs(x - self._x(self.hi)) else 'hi'
        if self.lo == self.hi:
            self._drag = 'lo' if x < self._x(self.lo) else 'hi'
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if not self._drag:
            return
        x = e.position().x() if hasattr(e, 'position') else e.x()
        pg = max(1, min(self.count, self._page(x)))
        if self._drag == 'lo':
            self.set_range(min(pg, self.hi), self.hi, emit=True)
        else:
            self.set_range(self.lo, max(pg, self.lo), emit=True)

    def mouseReleaseEvent(self, _e) -> None:
        self._drag = None


class Collapsible(QWidget):
    """Section header (arrow + title) that shows / hides its body."""

    def __init__(self, title: str, expanded: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName('RunPipelineSettingsSection')
        self.head = QToolButton()
        self.head.setObjectName('RunPipelineModuleSettingsHeader')
        self.head.setText(title)
        self.head.setCheckable(True)
        self.head.setChecked(expanded)
        self.head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.head.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.body = QWidget()
        self.body.setObjectName('RunPipelineModuleSettingsBody')
        self.form = QVBoxLayout(self.body)
        self.form.setContentsMargins(18, 2, 0, 6)
        self.form.setSpacing(4)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        self.head.toggled.connect(self._toggle)
        self._toggle(expanded)

    def _toggle(self, on: bool) -> None:
        self.head.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.body.setVisible(on)
        dlg = self.window()
        if isinstance(dlg, QDialog):
            dlg.adjustSize()

    def add_row(self, label: str, w: QWidget) -> None:
        row = QWidget()
        row.setObjectName('RunPipelineGeneralSettingRow')
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        lab = QLabel(label)
        lab.setObjectName('RunPipelineSettingLabel')
        h.addWidget(lab)
        h.addStretch(1)
        h.addWidget(w)
        self.form.addWidget(row)


def _section_title(text: str) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 6, 0, 2)
    lab = QLabel(text)
    lab.setObjectName('RunPipelineSectionTitle')
    line = QFrame()
    line.setObjectName('RunPipelineSectionLine')
    line.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    h.addWidget(lab)
    h.addWidget(line, 1)
    return w


class RunPipelineDialog(QDialog):
    def __init__(self, page_count: int, current_page: int, parent=None, proj=None,
                 page_range: Optional[Tuple[int, int]] = None,
                 open_module_settings: Optional[Callable[[str], None]] = None):
        """``page_range``: 0-based inclusive range preset (``(i, i)`` = run only page i)."""
        super().__init__(parent)
        self.setObjectName('RunPipelineDialog')
        self.setWindowTitle(self.tr('Run'))
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.result_opts: Optional[RunOptions] = None
        self.page_count, self.current_page, self.proj = page_count, current_page, proj
        self._open_settings = open_module_settings
        self._drag_pos: Optional[QPoint] = None
        m = pcfg.module

        surface = QFrame(self)
        surface.setObjectName('RunPipelineSurface')
        shadow = QGraphicsDropShadowEffect(surface)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(0, 0, 0, 70))
        surface.setGraphicsEffect(shadow)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.addWidget(surface)
        lay = QVBoxLayout(surface)
        lay.setContentsMargins(20, 14, 20, 16)
        lay.setSpacing(6)

        # ---- title -------------------------------------------------------------------
        top = QHBoxLayout()
        title = QLabel(self.tr('Run'))
        title.setObjectName('RunPipelineTitle')
        close = QToolButton()
        close.setObjectName('RunPipelineModuleConfigButton')
        close.setIcon(QIcon(themed_icon_path('titlebar_close.svg')))
        close.setIconSize(QSize(14, 14))
        close.setAutoRaise(True)
        close.setToolTip(self.tr('Close'))
        close.clicked.connect(self.reject)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(close)
        lay.addLayout(top)

        # ---- activate modules ----------------------------------------------------------
        lay.addWidget(_section_title(self.tr('Activate Modules')))
        stages = QFrame()
        stages.setObjectName('RunPipelineStages')
        grid = QGridLayout(stages)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        self.step_btns, self.pickers = {}, {}
        for r, s in enumerate(STEPS):
            act = QWidget()
            act.setObjectName('RunPipelineModuleActivator')
            ah = QHBoxLayout(act)
            ah.setContentsMargins(2, 1, 6, 1)
            ah.setSpacing(6)
            b = QToolButton()
            b.setObjectName('RunPipelineModuleButton')
            b.setCheckable(True)
            b.setChecked(bool(getattr(m, STEP_CFG[s])))
            b.setIcon(QIcon(themed_icon_path(STEP_ICON[s])))
            b.setIconSize(QSize(18, 18))
            lab = QLabel(self.tr(STEP_LABELS[s]))
            lab.setObjectName('RunPipelineSettingLabel')
            ah.addWidget(b)
            ah.addWidget(lab)
            ah.addStretch(1)
            grid.addWidget(act, r, 0)
            self.step_btns[s] = (b, act, lab)
            b.toggled.connect(lambda on, s=s: self._step_toggled(s, on))
            mt = STEP_MODULE.get(s)
            if mt:
                pk = ModuleMenuButton(mt)
                pk.setMinimumWidth(190)
                pk.languages_changed.connect(self._sync_languages)
                self.pickers[s] = pk
                grid.addWidget(pk, r, 1)
                cfg = QToolButton()
                cfg.setObjectName('RunPipelineModuleConfigButton')
                cfg.setIcon(QIcon(themed_icon_path('leftbar_config.svg')))
                cfg.setIconSize(QSize(16, 16))
                cfg.setAutoRaise(True)
                cfg.setToolTip(self.tr('Module settings'))
                cfg.clicked.connect(lambda _=False, mt=mt: self._module_settings(mt))
                grid.addWidget(cfg, r, 2)
        grid.setColumnStretch(0, 1)
        lay.addWidget(stages)

        # ---- settings: pages ------------------------------------------------------------
        lay.addWidget(_section_title(self.tr('Settings')))
        pr = QHBoxLayout()
        pl = QLabel(self.tr('Pages to Run'))
        pl.setObjectName('RunPipelineSettingLabel')
        self.p_from = QSpinBox()
        self.p_from.setObjectName('RunPipelineRangeStart')
        self.p_to = QSpinBox()
        self.p_to.setObjectName('RunPipelineRangeEnd')
        for sp in (self.p_from, self.p_to):
            sp.setRange(1, max(1, page_count))
            sp.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
            sp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            # room for the largest page number at the box's font (12px in the stylesheet) + padding
            sp.ensurePolished()
            digits = sp.fontMetrics().horizontalAdvance('0' * len(str(max(1, page_count))))
            sp.setFixedWidth(max(58, digits + 24))
        lo, hi = (1, page_count) if page_range is None else (page_range[0] + 1, page_range[1] + 1)
        self.p_from.setValue(lo)
        self.p_to.setValue(hi)
        self.progress_label = QLabel()
        self.progress_label.setObjectName('RunPipelineSettingLabel')
        pr.addWidget(pl)
        pr.addStretch(1)
        pr.addWidget(self.p_from)
        pr.addWidget(QLabel('–'))
        pr.addWidget(self.p_to)
        pr.addSpacing(10)
        pr.addWidget(self.progress_label)
        lay.addLayout(pr)
        self.bar = PageRangeBar(page_count)
        self.bar.set_range(lo, hi)
        lay.addWidget(self.bar)
        quick = QHBoxLayout()
        for text, fn in ((self.tr('All'), lambda: self._set_range(1, page_count)),
                         (self.tr('Current page'), lambda: self._set_range(current_page + 1, current_page + 1)),
                         (self.tr('From current'), lambda: self._set_range(current_page + 1, page_count))):
            qb = QPushButton(text)
            qb.setObjectName('RunPipelineSecondaryButton')
            qb.setFlat(True)
            qb.clicked.connect(fn)
            quick.addWidget(qb)
        quick.addStretch(1)
        lay.addLayout(quick)
        self.p_from.valueChanged.connect(lambda v: self._set_range(v, max(v, self.p_to.value())))
        self.p_to.valueChanged.connect(lambda v: self._set_range(min(v, self.p_from.value()), v))
        self.bar.range_changed.connect(self._set_range)

        # ---- per-step options -----------------------------------------------------------
        det = Collapsible(self.tr('Text Detection'))
        self.keep = QCheckBox()
        self.keep.setChecked(m.keep_existing_blocks)
        det.add_row(self.tr('Keep existing boxes (add only new ones)'), self.keep)
        self.full_page = QCheckBox()
        self.full_page.setChecked(m.full_page_raster)
        det.add_row(self.tr('Detector on the full page raster'), self.full_page)
        self.dedup_iou = QDoubleSpinBox()
        self.dedup_contain = QDoubleSpinBox()
        for sp, v in ((self.dedup_iou, m.dedup_iou), (self.dedup_contain, m.dedup_contain)):
            sp.setRange(0.05, 1.0)
            sp.setSingleStep(0.05)
            sp.setValue(float(v))
            sp.setFixedWidth(70)
        det.add_row(self.tr('Duplicate box IoU'), self.dedup_iou)
        det.add_row(self.tr('Duplicate box containment'), self.dedup_contain)
        ocr = Collapsible(self.tr('OCR'))
        self.force_ocr = QCheckBox()
        self.force_ocr.setChecked(m.force_ocr)
        self.force_ocr.setToolTip(self.tr(
            "Read again the boxes that already have text, including the boxes of a scanned page's hidden OCR "
            'layer (its text is often wrong): the OCR module reads them from the image.'))
        ocr.add_row(self.tr('OCR boxes that already have text'), self.force_ocr)
        inp = Collapsible(self.tr('Inpainting'))
        note = QLabel(self.tr('Module options: the settings button next to the inpainter.'))
        note.setObjectName('RunPipelineSettingLabel')
        note.setWordWrap(True)
        inp.form.addWidget(note)
        tr = Collapsible(self.tr('Translation'), expanded=True)
        from pdftranslator.modules.translators.base import LANGUAGES
        self.src = QComboBox()
        self.src.setObjectName('RunPipelineSourceComboBox')
        self.tgt = QComboBox()
        self.tgt.setObjectName('RunPipelineTargetComboBox')
        for cb, val in ((self.src, m.translate_source), (self.tgt, m.translate_target)):
            cb.setProperty('bottomBorderSelector', True)
            cb.addItems(LANGUAGES)
            cb.setCurrentText(val)
            cb.setMinimumWidth(150)
        tr.add_row(self.tr('Source'), self.src)
        tr.add_row(self.tr('Target'), self.tgt)
        self.keep_target = QCheckBox()
        self.keep_target.setChecked(m.keep_target_language)
        tr.add_row(self.tr('Keep text already in the target language'), self.keep_target)
        self.keep_short = QCheckBox()
        self.keep_short.setChecked(m.keep_short_table_cells)
        tr.add_row(self.tr('Keep 1-2 word table cells'), self.keep_short)
        self.src.currentTextChanged.connect(lambda t: self._lang_from_combo('translate_source', t))
        self.tgt.currentTextChanged.connect(lambda t: self._lang_from_combo('translate_target', t))
        for sec in (det, ocr, inp, tr):
            lay.addWidget(sec)

        # ---- buttons ----------------------------------------------------------------------
        bl = QHBoxLayout()
        bl.addStretch(1)
        self.cont_btn = QPushButton(self.tr('Continue'))
        self.cont_btn.setObjectName('RunPipelineSecondaryButton')
        self.cont_btn.setToolTip(self.tr('Skip steps a page has already finished'))
        self.run_btn = QPushButton(self.tr('Run'))
        self.run_btn.setObjectName('RunPipelinePrimaryButton')
        self.run_btn.setToolTip(self.tr('Run every selected step on the chosen pages'))
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(lambda: self._accept(False))
        self.cont_btn.clicked.connect(lambda: self._accept(True))
        bl.addWidget(self.cont_btn)
        bl.addWidget(self.run_btn)
        lay.addSpacing(4)
        lay.addLayout(bl)

        for s in STEPS:
            self._step_toggled(s, self.step_btns[s][0].isChecked())
        self._update_progress()
        self.setMinimumWidth(520)

    # ---- pages ------------------------------------------------------------------------------
    def _set_range(self, lo: int, hi: int) -> None:
        lo, hi = sorted((int(lo), int(hi)))
        for sp, v in ((self.p_from, lo), (self.p_to, hi)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self.bar.set_range(lo, hi)
        self._update_progress()

    def _finished(self) -> List[bool]:
        if self.proj is None:
            return [False] * self.page_count
        need = 0
        for s in STEPS:
            if self.step_btns[s][0].isChecked():
                need |= int(STEP_FLAG[s])
        out = []
        for i in range(self.page_count):
            try:
                code = int(self.proj.page(i).finish_code)
            except Exception:
                code = 0
            out.append(bool(need) and code & need == need)
        return out

    def _update_progress(self) -> None:
        done = self._finished()
        self.bar.set_done(done)
        lo, hi = self.p_from.value(), self.p_to.value()
        n = sum(done[lo - 1:hi])
        self.progress_label.setText(self.tr('progress {}/{}').format(n, hi - lo + 1))

    def pages(self) -> Optional[List[int]]:
        lo, hi = self.p_from.value(), self.p_to.value()
        if lo == 1 and hi == self.page_count:
            return None
        return list(range(lo - 1, hi))

    # ---- modules ------------------------------------------------------------------------------
    def _step_toggled(self, s: str, on: bool) -> None:
        _, act, lab = self.step_btns[s]
        act.setProperty('moduleActive', 'true' if on else 'false')
        act.style().unpolish(act)
        act.style().polish(act)
        lab.setEnabled(on)
        if s in self.pickers:
            self.pickers[s].setEnabled(on)
            self.pickers[s].setProperty('moduleActive', 'true' if on else 'false')
            self.pickers[s].style().unpolish(self.pickers[s])
            self.pickers[s].style().polish(self.pickers[s])
        if hasattr(self, 'progress_label'):
            self._update_progress()

    def _module_settings(self, module_type: str) -> None:
        if self._open_settings is not None:
            self._open_settings(module_type)
        for pk in self.pickers.values():
            pk.sync()

    def _sync_languages(self) -> None:
        for cb, val in ((self.src, pcfg.module.translate_source), (self.tgt, pcfg.module.translate_target)):
            cb.blockSignals(True)
            cb.setCurrentText(val)
            cb.blockSignals(False)

    def _lang_from_combo(self, attr: str, value: str) -> None:
        setattr(pcfg.module, attr, value)
        if 'translate' in self.pickers:
            self.pickers['translate'].sync()

    def _accept(self, continue_mode: bool) -> None:
        m = pcfg.module
        for s, (b, _, _) in self.step_btns.items():
            setattr(m, STEP_CFG[s], b.isChecked())
        m.keep_existing_blocks = self.keep.isChecked()
        m.force_ocr = self.force_ocr.isChecked()
        m.full_page_raster = self.full_page.isChecked()
        m.dedup_iou = float(self.dedup_iou.value())
        m.dedup_contain = float(self.dedup_contain.value())
        m.keep_target_language = self.keep_target.isChecked()
        m.keep_short_table_cells = self.keep_short.isChecked()
        m.translate_source = self.src.currentText()
        m.translate_target = self.tgt.currentText()
        self.result_opts = RunOptions.from_config(pages=self.pages(), continue_mode=continue_mode)
        pcfg.save()
        self.accept()

    # ---- frameless window: drag by the surface ---------------------------------------------
    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            gp = e.globalPosition().toPoint() if hasattr(e, 'globalPosition') else e.globalPos()
            self._drag_pos = gp - self.frameGeometry().topLeft()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._drag_pos is not None and e.buttons() & Qt.MouseButton.LeftButton:
            gp = e.globalPosition().toPoint() if hasattr(e, 'globalPosition') else e.globalPos()
            self.move(gp - self._drag_pos)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(e)
