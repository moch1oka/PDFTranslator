"""Config panel (BT ``ConfigPanel`` + ``ModuleParamDialog``): one page per module type
(selector + generated parameter editor) and a general page (languages, fonts, layout,
render, project). Values are written straight into ``pcfg``; ``pcfg.save()`` on close."""
from __future__ import annotations

from typing import Dict

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                            QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QScrollArea,
                            QSpinBox, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from pdftranslator.modules import MODULE_TYPES, get_module_params, valid_module_keys
from pdftranslator.modules.translators.base import LANGUAGES
from pdftranslator.utils.config import pcfg

MODULE_TITLES = {'textdetector': 'Text detection', 'ocr': 'OCR', 'inpainter': 'Inpaint',
                 'translator': 'Translator', 'qualitychecker': 'Quality check'}


class ModuleParamWidget(QWidget):
    """Editor generated from a module's ``params`` metadata (BT ``ParamWidget``)."""
    param_changed = Signal(str, str, object)  # module key, param key, value

    def __init__(self, module_type: str, parent=None):
        super().__init__(parent)
        self.setObjectName('ModuleParamContent')
        self.module_type = module_type
        self.form = QFormLayout(self)
        self.key = ''

    def load(self, key: str) -> None:
        self.key = key
        while self.form.rowCount():
            self.form.removeRow(0)
        store: Dict = pcfg.module.get_params(self.module_type)
        meta = get_module_params(self.module_type, key) or {}
        cfg = store.setdefault(key, {})
        desc = meta.get('description')
        if isinstance(desc, str) and desc:
            lab = QLabel(desc)
            lab.setWordWrap(True)
            self.form.addRow(lab)
        for pk, pm in meta.items():
            if pk == 'description':
                continue
            if not isinstance(pm, dict):
                pm = {'value': pm}  # plain value (BT style, e.g. 'delay': 0.0)
            cur = cfg.get(pk)
            if not isinstance(cur, dict):
                cfg[pk] = cur = dict(pm)
            value = cur.get('value', pm.get('value'))
            ptype = pm.get('type', 'editor' if isinstance(pm.get('value'), str) else
                           'checkbox' if isinstance(pm.get('value'), bool) else 'number')
            name = pm.get('display_name') or pk
            w = self._editor(pk, ptype, pm, value)
            if pm.get('description'):
                w.setToolTip(pm['description'])
            self.form.addRow(name, w)

    def _editor(self, pk: str, ptype: str, pm: Dict, value) -> QWidget:
        if ptype == 'selector':
            w = QComboBox()
            for o in pm.get('options', []):
                w.addItem(str(o), o)
            idx = w.findData(value)
            w.setCurrentIndex(idx if idx >= 0 else 0)
            w.currentIndexChanged.connect(lambda _i, w=w, pk=pk: self._set(pk, w.currentData()))
            return w
        if ptype == 'checkbox':
            w = QCheckBox()
            w.setChecked(bool(value))
            w.toggled.connect(lambda v, pk=pk: self._set(pk, bool(v)))
            return w
        w = QLineEdit(str(value) if value is not None else '')
        if ptype == 'secret':
            w.setEchoMode(QLineEdit.EchoMode.Password)
            w.setPlaceholderText(self.tr('(may be empty)'))
        typ = type(pm.get('value'))

        def commit(w=w, pk=pk, typ=typ):
            txt = w.text()
            try:
                v = typ(txt) if typ in (int, float) else txt
            except ValueError:
                w.setStyleSheet('QLineEdit { border: 1px solid red; }')
                return
            w.setStyleSheet('')
            self._set(pk, v)
        w.editingFinished.connect(commit)
        return w

    def _set(self, pk: str, value) -> None:
        pcfg.module.get_params(self.module_type)[self.key][pk]['value'] = value
        self.param_changed.emit(self.key, pk, value)


class ModulePage(QWidget):
    module_changed = Signal(str, str)

    def __init__(self, module_type: str, parent=None):
        super().__init__(parent)
        self.module_type = module_type
        self.selector = QComboBox()
        for k in valid_module_keys(module_type):
            self.selector.addItem(k, k)
        self.params = ModuleParamWidget(module_type)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr(MODULE_TITLES[module_type])))
        top.addWidget(self.selector, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.params)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(scroll)
        self.selector.currentIndexChanged.connect(self._on_select)
        self.sync()

    def sync(self) -> None:
        key = pcfg.module.get_selected(self.module_type)
        self.selector.blockSignals(True)
        idx = self.selector.findData(key)
        self.selector.setCurrentIndex(max(0, idx))
        self.selector.blockSignals(False)
        self.params.load(self.selector.currentData())

    def _on_select(self, _i) -> None:
        key = self.selector.currentData()
        setattr(pcfg.module, self.module_type, key)
        self.params.load(key)
        self.module_changed.emit(self.module_type, key)


class GeneralPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        m, f = pcfg.module, QFormLayout(self)
        self.src = QComboBox(); self.tgt = QComboBox()
        for lang in LANGUAGES:
            self.src.addItem(lang); self.tgt.addItem(lang)
        self.src.setCurrentText(m.translate_source); self.tgt.setCurrentText(m.translate_target)
        self.src.currentTextChanged.connect(lambda v: setattr(m, 'translate_source', v))
        self.tgt.currentTextChanged.connect(lambda v: setattr(m, 'translate_target', v))
        f.addRow(self.tr('Source language'), self.src)
        f.addRow(self.tr('Target language'), self.tgt)
        f.addRow(self.tr('Keep text already in the target language, bullets and numbers'), self._check(m, 'keep_target_language'))
        cells = self._check(m, 'keep_short_table_cells')
        cells.setToolTip(self.tr('Table cells of 1-2 words (e.g. "saw", "I enjoyed" in a grammar table) are kept '
                                 'as they are: machine translation of a lone word is often wrong'))
        f.addRow(self.tr('Keep short table cells (1-2 words)'), cells)

        self.font = QLineEdit(pcfg.pdf.default_font_path)
        self.font.setPlaceholderText(self.tr('Empty = Times New Roman found on this system / fonts/'))
        self.font.editingFinished.connect(lambda: setattr(pcfg.pdf, 'default_font_path', self.font.text().strip()))
        b = QToolButton(); b.setText('…'); b.clicked.connect(self._browse_font)
        row = QHBoxLayout(); row.addWidget(self.font); row.addWidget(b)
        f.addRow(self.tr('Default font file'), row)

        f.addRow(self.tr('Raster DPI (canvas, OCR of pages)'), self._spin(pcfg.pdf, 'raster_dpi', 72, 600))
        f.addRow(self.tr('Default line spacing'), self._dspin(pcfg.layout, 'default_line_spacing', 0.8, 3, 0.01))
        f.addRow(self.tr('Page margin (pt)'), self._dspin(pcfg.layout, 'page_margin_pt', 0, 144, 1))
        f.addRow(self.tr('Line spacing step'), self._dspin(pcfg.layout, 'line_spacing_step', 0.001, 0.2, 0.005))
        f.addRow(self.tr('Dedup IoU'), self._dspin(m, 'dedup_iou', 0.05, 1, 0.05))
        f.addRow(self.tr('Dedup containment'), self._dspin(m, 'dedup_contain', 0.05, 1, 0.05))
        f.addRow(self.tr('Keep existing boxes when detecting'), self._check(m, 'keep_existing_blocks'))
        f.addRow(self.tr('OCR boxes that already have text'), self._check(m, 'force_ocr'))
        f.addRow(self.tr('Detector on full page raster (not only images)'), self._check(m, 'full_page_raster'))
        self.suffix = QLineEdit(pcfg.render.output_suffix)
        self.suffix.editingFinished.connect(lambda: setattr(pcfg.render, 'output_suffix', self.suffix.text().strip() or '.vi.pdf'))
        f.addRow(self.tr('Output PDF suffix'), self.suffix)
        f.addRow(self.tr('JSON backups kept'), self._spin(pcfg.project, 'backup_keep', 1, 200))

    def _browse_font(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, self.tr('Font file'), '', 'Fonts (*.ttf *.otf *.ttc)')
        if p:
            self.font.setText(p)
            pcfg.pdf.default_font_path = p

    @staticmethod
    def _spin(obj, attr, lo, hi):
        w = QSpinBox(); w.setRange(lo, hi); w.setValue(int(getattr(obj, attr)))
        w.valueChanged.connect(lambda v: setattr(obj, attr, int(v)))
        return w

    @staticmethod
    def _dspin(obj, attr, lo, hi, step):
        w = QDoubleSpinBox(); w.setDecimals(3); w.setRange(lo, hi); w.setSingleStep(step); w.setValue(float(getattr(obj, attr)))
        w.valueChanged.connect(lambda v: setattr(obj, attr, float(v)))
        return w

    @staticmethod
    def _check(obj, attr):
        w = QCheckBox(); w.setChecked(bool(getattr(obj, attr)))
        w.toggled.connect(lambda v: setattr(obj, attr, bool(v)))
        return w


class ConfigPanel(QDialog):
    module_changed = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('ConfigPanel')
        self.setWindowTitle(self.tr('Settings'))
        self.resize(760, 560)
        self.nav = QListWidget()
        self.nav.setFixedWidth(170)
        self.stack = QStackedWidget()
        self.pages: Dict[str, ModulePage] = {}
        for t in MODULE_TYPES:
            p = ModulePage(t)
            p.module_changed.connect(self.module_changed)
            self.pages[t] = p
            self.nav.addItem(self.tr(MODULE_TITLES[t]))
            self.stack.addWidget(p)
        self.general = GeneralPage()
        self.nav.addItem(self.tr('General'))
        self.stack.addWidget(self.general)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.accept)
        bb.accepted.connect(self.accept)
        body = QHBoxLayout()
        body.addWidget(self.nav)
        body.addWidget(self.stack, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(body)
        lay.addWidget(bb)

    def show_module(self, module_type: str) -> None:
        self.pages[module_type].sync()
        self.nav.setCurrentRow(MODULE_TYPES.index(module_type))
        self.show()
        self.raise_()

    def sync(self) -> None:
        for p in self.pages.values():
            p.sync()

    def done(self, r) -> None:
        # editors commit on focus-out; make sure the last one did before saving
        fw = self.focusWidget()
        if isinstance(fw, QLineEdit):
            fw.editingFinished.emit()
        pcfg.save()
        super().done(r)
