"""Settings (BT ``ConfigPanel``). Pages, in order:

- General: theme, startup, PDF raster DPI (0 = native), output, cache folder (+ size, clear),
  free VRAM, updates (version, fork, branch, check now, mirrors, auto install);
- LLM providers: base URL / API key / models of OpenAI, Gemini, OpenRouter, DeepSeek,
  LM Studio, Ollama, and the Codex (ChatGPT) sign-in, shared by the LLM OCR, translator and
  inpainter;
- Text detection, OCR, Inpaint, Translator, Quality check: the settings that apply whatever
  module is chosen at the top, then the module dropdown and its generated parameters;
- Typesetting: font, line spacing, page margin, line spacing step.

Values are written straight into ``pcfg``; ``pcfg.save()`` on close."""
from __future__ import annotations

import os
import os.path as osp
import threading
from typing import Callable, Dict, Optional

from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                            QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                            QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QStackedWidget,
                            QToolButton, QVBoxLayout, QWidget)

from pdftranslator.modules import MODULE_TYPES, get_module_params, valid_module_keys
from pdftranslator.modules.translators.base import LANGUAGES
from pdftranslator.utils.config import pcfg

MODULE_TITLES = {'textdetector': 'Text detection', 'ocr': 'OCR', 'inpainter': 'Inpaint',
                 'translator': 'Translator', 'qualitychecker': 'Quality check'}


def _spin(obj, attr, lo, hi, special: str = ''):
    w = QSpinBox()
    w.setRange(lo, hi)
    if special:
        w.setSpecialValueText(special)
    w.setValue(int(getattr(obj, attr)))
    w.valueChanged.connect(lambda v: setattr(obj, attr, int(v)))
    return w


def _dspin(obj, attr, lo, hi, step):
    w = QDoubleSpinBox()
    w.setDecimals(3)
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(float(getattr(obj, attr)))
    w.valueChanged.connect(lambda v: setattr(obj, attr, float(v)))
    return w


def _check(obj, attr, tip: str = ''):
    w = QCheckBox()
    w.setChecked(bool(getattr(obj, attr)))
    w.toggled.connect(lambda v: setattr(obj, attr, bool(v)))
    if tip:
        w.setToolTip(tip)
    return w


def _line(obj, attr, placeholder: str = '', default: str = ''):
    w = QLineEdit(str(getattr(obj, attr) or ''))
    w.setPlaceholderText(placeholder)
    w.editingFinished.connect(lambda: setattr(obj, attr, w.text().strip() or default))
    return w


def _group(title: str) -> (QGroupBox, QFormLayout):
    g = QGroupBox(title)
    f = QFormLayout(g)
    f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return g, f


def _scroll(inner: QWidget) -> QScrollArea:
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setFrameShape(QFrame.Shape.NoFrame)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    s.setWidget(inner)
    return s


def _fmt_size(n: int) -> str:
    """
    >>> _fmt_size(0), _fmt_size(1536), _fmt_size(5 * 1024 ** 3)
    ('0 B', '1.5 KB', '5.0 GB')
    """
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n} B' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} GB'


class _Bridge(QObject):
    """Hands results of background jobs (update check, Codex sign-in) to the GUI thread."""
    done = Signal(object, object)   # callback, result


_BRIDGE: Optional[_Bridge] = None


def run_bg(job: Callable[[], object], then: Callable[[object], None]) -> None:
    global _BRIDGE
    if _BRIDGE is None:
        _BRIDGE = _Bridge()
        _BRIDGE.done.connect(lambda cb, res: cb(res))

    def work():
        try:
            res = job()
        except Exception as e:  # shown by the callback
            res = e
        _BRIDGE.done.emit(then, res)
    threading.Thread(target=work, daemon=True).start()


# ---- module pages ------------------------------------------------------------------------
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
    """Global settings of the step (``global_box``), then the module dropdown and its params."""
    module_changed = Signal(str, str)

    def __init__(self, module_type: str, global_box: Optional[QWidget] = None, parent=None):
        super().__init__(parent)
        self.module_type = module_type
        self.selector = QComboBox()
        for k in valid_module_keys(module_type):
            self.selector.addItem(k, k)
        self.params = ModuleParamWidget(module_type)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        if global_box is not None:
            lay.addWidget(global_box)
        g, f = _group(self.tr('Module'))
        f.addRow(self.tr(MODULE_TITLES[module_type]), self.selector)
        f.addRow(self.params)
        lay.addWidget(g)
        lay.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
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


def detection_globals() -> QGroupBox:
    m = pcfg.module
    g, f = _group('Text detection (all detectors)')
    f.addRow('Keep existing boxes when detecting', _check(m, 'keep_existing_blocks'))
    f.addRow('Detector on the full page raster (not only images)', _check(m, 'full_page_raster'))
    f.addRow('Duplicate box IoU', _dspin(m, 'dedup_iou', 0.05, 1, 0.05))
    f.addRow('Duplicate box containment', _dspin(m, 'dedup_contain', 0.05, 1, 0.05))
    return g


def ocr_globals() -> QGroupBox:
    g, f = _group('OCR (all engines)')
    f.addRow('OCR boxes that already have text', _check(
        pcfg.module, 'force_ocr', 'Read again the boxes that already have text, including the boxes of a scanned '
                                  "page's hidden OCR layer (its text is often wrong): the OCR module reads them "
                                  'from the image.'))
    return g


class TranslatorGlobals(QGroupBox):
    def __init__(self, parent=None):
        super().__init__('Translation (all translators)', parent)
        m = pcfg.module
        f = QFormLayout(self)
        self.src, self.tgt = QComboBox(), QComboBox()
        for cb, attr in ((self.src, 'translate_source'), (self.tgt, 'translate_target')):
            cb.addItems(LANGUAGES)
            cb.setCurrentText(getattr(m, attr))
            cb.currentTextChanged.connect(lambda v, attr=attr: setattr(m, attr, v))
        f.addRow('Source language', self.src)
        f.addRow('Target language', self.tgt)
        f.addRow('Keep text already in the target language, bullets and numbers', _check(m, 'keep_target_language'))
        f.addRow('Keep short table cells (1-2 words)', _check(
            m, 'keep_short_table_cells', 'Table cells of 1-2 words (e.g. "saw", "I enjoyed" in a grammar table) are '
                                         'kept as they are: machine translation of a lone word is often wrong'))

    def sync(self) -> None:
        for cb, attr in ((self.src, 'translate_source'), (self.tgt, 'translate_target')):
            cb.blockSignals(True)
            cb.setCurrentText(getattr(pcfg.module, attr))
            cb.blockSignals(False)


# ---- typesetting ---------------------------------------------------------------------------
class TypesettingPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        g, f = _group(self.tr('Typesetting'))
        self.font = QLineEdit(pcfg.pdf.default_font_path)
        self.font.setPlaceholderText(self.tr('Empty = Times New Roman found on this system / fonts/'))
        self.font.editingFinished.connect(lambda: setattr(pcfg.pdf, 'default_font_path', self.font.text().strip()))
        b = QToolButton()
        b.setText('…')
        b.clicked.connect(self._browse_font)
        row = QHBoxLayout()
        row.addWidget(self.font)
        row.addWidget(b)
        f.addRow(self.tr('Default font file'), row)
        f.addRow(self.tr('Default line spacing'), _dspin(pcfg.layout, 'default_line_spacing', 0.8, 3, 0.01))
        f.addRow(self.tr('Page margin (pt)'), _dspin(pcfg.layout, 'page_margin_pt', 0, 144, 1))
        f.addRow(self.tr('Line spacing step (fitting)'), _dspin(pcfg.layout, 'line_spacing_step', 0.001, 0.2, 0.005))
        lay.addWidget(g)
        lay.addStretch(1)
        QVBoxLayout(self).addWidget(_scroll(inner))

    def _browse_font(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, self.tr('Font file'), '', 'Fonts (*.ttf *.otf *.ttc)')
        if p:
            self.font.setText(p)
            pcfg.pdf.default_font_path = p


# ---- general -----------------------------------------------------------------------------
class GeneralPage(QWidget):
    theme_changed = Signal()
    free_vram_requested = Signal()
    cache_dir_changed = Signal(str, str)   # old root, new root
    check_update_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)

        # application
        g, f = _group(self.tr('Application'))
        self.theme = QComboBox()
        self.theme.addItem(self.tr('Light'), False)
        self.theme.addItem(self.tr('Dark'), True)
        self.theme.setCurrentIndex(1 if pcfg.darkmode else 0)
        self.theme.currentIndexChanged.connect(self._theme)
        f.addRow(self.tr('Theme'), self.theme)
        f.addRow(self.tr('Reopen the last project at startup'), _check(pcfg, 'reopen_last_project'))
        self.vram = QPushButton(self.tr('Free VRAM / unload models'))
        self.vram.setToolTip(self.tr('Unload every loaded model (detector, OCR, inpainter, translator); they load '
                                     'again on the next run.'))
        self.vram.clicked.connect(self.free_vram_requested.emit)
        f.addRow(self.tr('Memory'), self.vram)
        self.reset_dont_ask = QPushButton(self.tr('Show all confirmations again'))
        self.reset_dont_ask.clicked.connect(self._reset_dont_ask)
        f.addRow(self.tr('Confirmations'), self.reset_dont_ask)
        lay.addWidget(g)

        # PDF / output
        g, f = _group(self.tr('PDF and output'))
        dpi = _spin(pcfg.pdf, 'raster_dpi', 0, 600, self.tr('Native'))
        dpi.setToolTip(self.tr('Resolution the pages are rasterised at (canvas, OCR of pages). 0 / Native: the '
                               'resolution of the images in the PDF, found once for the whole document.'))
        f.addRow(self.tr('Raster DPI (0 = native)'), dpi)
        f.addRow(self.tr('Output PDF suffix'), _line(pcfg.render, 'output_suffix', '.vi.pdf', '.vi.pdf'))
        f.addRow(self.tr('JSON backups kept'), _spin(pcfg.project, 'backup_keep', 1, 200))
        lay.addWidget(g)

        # cache
        g, f = _group(self.tr('Cache'))
        f.addRow(self.tr('Use the page cache'), _check(pcfg.cache, 'enabled'))
        from pdftranslator.utils import shared
        self.cache_dir = QLineEdit(pcfg.cache.dir)
        self.cache_dir.setPlaceholderText(shared.cache_dir)
        self.cache_dir.editingFinished.connect(lambda: self._set_cache_dir(self.cache_dir.text().strip()))
        b = QToolButton()
        b.setText('…')
        b.clicked.connect(self._browse_cache)
        row = QHBoxLayout()
        row.addWidget(self.cache_dir)
        row.addWidget(b)
        f.addRow(self.tr('Cache folder'), row)
        f.addRow(self.tr('Extraction processes (0 = auto)'), _spin(pcfg.cache, 'workers', 0, 32))
        self.cache_size = QLabel('…')
        self.cache_size.setWordWrap(True)
        self.clear_btn = QPushButton(self.tr('Clear cache'))
        self.clear_btn.setToolTip(self.tr('Delete the cache of every PDF except the open one (page images, '
                                          'inpainted images and masks of closed projects are lost).'))
        self.clear_btn.clicked.connect(self._clear_cache)
        open_btn = QPushButton(self.tr('Open folder'))
        open_btn.clicked.connect(self._open_cache)
        f.addRow(self.tr('Size'), self.cache_size)
        row = QHBoxLayout()
        row.addWidget(open_btn)
        row.addWidget(self.clear_btn)
        row.addStretch(1)
        f.addRow('', row)
        lay.addWidget(g)

        # updates / installation
        g, f = _group(self.tr('Updates and installation'))
        from pdftranslator.utils.updater import version_string
        self.version = QLabel(version_string())
        self.version.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        f.addRow(self.tr('Current version'), self.version)
        f.addRow(self.tr('Update source (GitHub fork)'), _line(pcfg.update, 'fork', 'owner/repo', 'moch1oka/PDFTranslator'))
        f.addRow(self.tr('Branch'), _line(pcfg.update, 'branch', 'main', 'main'))
        f.addRow(self.tr('Check for updates at startup'), _check(pcfg.update, 'check_on_startup'))
        self.check_btn = QPushButton(self.tr('Check for updates'))
        self.check_btn.clicked.connect(self.check_update_requested.emit)
        f.addRow('', self.check_btn)
        f.addRow(self.tr('Install missing libraries automatically'), _check(
            pcfg.update, 'auto_install', 'When a module needs a Python package that is not installed, install it '
                                         'with pip (torch: the CUDA or CPU build that fits this computer).'))
        f.addRow(self.tr('PyPI mirror (index URL)'), _line(pcfg.update, 'pypi_mirror', 'https://pypi.org/simple'))
        f.addRow(self.tr('Hugging Face mirror'), _line(pcfg.update, 'hf_mirror', 'https://hf-mirror.com'))
        self.torch_btn = QPushButton(self.tr('Install / repair PyTorch'))
        self.torch_btn.setToolTip(self.tr('Install the PyTorch build that fits this computer: CUDA when an NVIDIA GPU '
                                          'is found, CPU otherwise.'))
        self.torch_btn.clicked.connect(self._install_torch)
        self.torch_label = QLabel('')
        self.torch_label.setWordWrap(True)
        f.addRow(self.tr('PyTorch'), self.torch_btn)
        f.addRow('', self.torch_label)
        lay.addWidget(g)
        lay.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
        self.keep_dirs = []          # cache folders not to delete (the open project)
        QTimer.singleShot(0, self.refresh_cache_size)
        QTimer.singleShot(0, self._torch_status)

    # theme
    def _theme(self, _i) -> None:
        pcfg.darkmode = bool(self.theme.currentData())
        self.theme_changed.emit()

    def sync_theme(self) -> None:
        self.theme.blockSignals(True)
        self.theme.setCurrentIndex(1 if pcfg.darkmode else 0)
        self.theme.blockSignals(False)

    def _reset_dont_ask(self) -> None:
        pcfg.dont_ask.clear()
        self.reset_dont_ask.setText(self.tr('Done'))

    # cache
    def _root(self) -> str:
        from pdftranslator.pdf.cache import default_root
        return osp.abspath(default_root())

    def refresh_cache_size(self) -> None:
        from pdftranslator.pdf.cache import dir_size
        root = self._root()
        self.cache_size.setText(_fmt_size(dir_size(root)) if osp.isdir(root) else '0 B')
        self.cache_size.setToolTip(root)

    def _browse_cache(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self.tr('Cache folder'), self._root())
        if d:
            self.cache_dir.setText(d)
            self._set_cache_dir(d)

    def _set_cache_dir(self, d: str) -> None:
        old = self._root()
        if osp.normcase(osp.abspath(d or old)) == osp.normcase(old) and d == pcfg.cache.dir:
            return
        pcfg.cache.dir = d
        new = self._root()
        if osp.normcase(new) != osp.normcase(old):
            self.cache_dir_changed.emit(old, new)
        self.refresh_cache_size()

    def _clear_cache(self) -> None:
        if QMessageBox.question(self, self.tr('Clear cache'), self.tr(
                'Delete the cache of every PDF except the open one?\n\nPage images are made again when a PDF is '
                'opened; inpainted images and masks of other projects are lost.')) != QMessageBox.StandardButton.Yes:
            return
        from pdftranslator.pdf.cache import clear_cache
        freed = clear_cache(self._root(), keep=self.keep_dirs)
        self.refresh_cache_size()
        QMessageBox.information(self, self.tr('Clear cache'), self.tr('{} freed.').format(_fmt_size(freed)))

    def _open_cache(self) -> None:
        root = self._root()
        os.makedirs(root, exist_ok=True)
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(root))

    # torch
    def _torch_status(self) -> None:
        from importlib import metadata
        try:
            v = metadata.version('torch')
        except metadata.PackageNotFoundError:
            v = ''
        self.torch_label.setText(self.tr('installed: {}').format(v) if v else self.tr('not installed'))

    def _install_torch(self) -> None:
        from pdftranslator.utils.package_installer import torch_profile
        prof = torch_profile()
        if QMessageBox.question(self, 'PyTorch', self.tr(
                'Install PyTorch ({}) from {}?\n\nThis downloads up to 3 GB.').format(
                prof['name'], prof['index_url'])) != QMessageBox.StandardButton.Yes:
            return
        self.torch_btn.setEnabled(False)
        self.torch_label.setText(self.tr('installing {}…').format(prof['name']))
        from pdftranslator.utils.package_installer import pip_install

        def done(res):
            self.torch_btn.setEnabled(True)
            if isinstance(res, Exception):
                self.torch_label.setText(str(res)[:200])
            else:
                self._torch_status()
        run_bg(lambda: pip_install(['torch', 'torchvision'], upgrade=True), done)


# ---- LLM providers -------------------------------------------------------------------------
class LLMProvidersPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        from pdftranslator.utils.llm_profiles import CODEX, PROVIDERS
        inner = QWidget()
        lay = QVBoxLayout(inner)
        note = QLabel(self.tr('Keys and models set here are used by the LLM OCR, LLM translator and LLM inpainter '
                              'when their Provider is not "Custom". Keys are stored in config/config.json.'))
        note.setWordWrap(True)
        lay.addWidget(note)
        self.edits = {}
        for prov in PROVIDERS:
            if prov == CODEX:
                lay.addWidget(self._codex_box())
                continue
            lay.addWidget(self._provider_box(prov))
        lay.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))

    def _provider_box(self, prov: str) -> QGroupBox:
        from pdftranslator.utils.llm_profiles import default_profile, profile, set_profile_value
        p, d = profile(prov), default_profile(prov)
        g, f = _group(prov)

        def edit(key, label, secret=False, placeholder=''):
            w = QLineEdit(str(p.get(key) or ''))
            if secret:
                w.setEchoMode(QLineEdit.EchoMode.Password)
            w.setPlaceholderText(placeholder or str(d.get(key) or ''))
            w.editingFinished.connect(lambda: set_profile_value(prov, key, w.text().strip()))
            f.addRow(label, w)
            self.edits[(prov, key)] = w
            return w
        edit('base_url', self.tr('Base URL'))
        if d.get('require_api_key', True):
            edit('api_key', self.tr('API key'), secret=True, placeholder=self.tr('(required)'))
        else:
            edit('api_key', self.tr('API key (optional)'), secret=True, placeholder='')
        edit('model', self.tr('Default model'))
        opts = QLineEdit(', '.join(p.get('model_options') or []))
        opts.setPlaceholderText(', '.join(d.get('model_options') or []))
        opts.setToolTip(self.tr('Models listed in the module menus (comma separated).'))
        opts.editingFinished.connect(lambda: set_profile_value(
            prov, 'model_options', [s.strip() for s in opts.text().split(',') if s.strip()]))
        f.addRow(self.tr('Model list'), opts)
        if d.get('image_model') or d.get('image_model_options'):
            edit('image_model', self.tr('Image model (inpaint)'))
        return g

    def _codex_box(self) -> QGroupBox:
        g, f = _group('Codex (ChatGPT sign-in)')
        self.codex_status = QLabel()
        self.codex_status.setWordWrap(True)
        f.addRow(self.tr('Account'), self.codex_status)
        self.codex_login = QPushButton(self.tr('Sign in with ChatGPT'))
        self.codex_import = QPushButton(self.tr('Use Codex CLI sign-in'))
        self.codex_import.setToolTip(self.tr('Take the sign-in of the Codex CLI (~/.codex/auth.json).'))
        self.codex_logout = QPushButton(self.tr('Sign out'))
        self.codex_models = QPushButton(self.tr('Refresh models'))
        for pair in ((self.codex_login, self.codex_import), (self.codex_models, self.codex_logout)):
            row = QHBoxLayout()
            for b in pair:
                row.addWidget(b)
            row.addStretch(1)
            f.addRow(row)
        self.codex_login.clicked.connect(self._codex_sign_in)
        self.codex_import.clicked.connect(self._codex_import)
        self.codex_logout.clicked.connect(self._codex_sign_out)
        self.codex_models.clicked.connect(self._codex_refresh)
        self._codex_sync()
        return g

    def _codex_sync(self, msg: str = '') -> None:
        from pdftranslator.modules.codex import account
        on = account.signed_in()
        self.codex_status.setText(msg or (self.tr('Signed in: {}').format(account.label() or '?') if on
                                          else self.tr('Not signed in')))
        self.codex_logout.setEnabled(on)
        self.codex_models.setEnabled(on)

    def _codex_sign_in(self) -> None:
        from pdftranslator.modules.codex import account
        self.codex_login.setEnabled(False)
        self.codex_status.setText(self.tr('Finish the sign-in in your browser…'))

        def done(res):
            self.codex_login.setEnabled(True)
            self._codex_sync(self.tr('Sign-in failed: {}').format(res) if isinstance(res, Exception) else '')
        run_bg(lambda: account.login(timeout=300), done)

    def _codex_import(self) -> None:
        from pdftranslator.modules.codex import account
        try:
            account.import_codex_cli()
            self._codex_sync()
        except Exception as e:
            self._codex_sync(self.tr('Codex CLI sign-in not found: {}').format(e))

    def _codex_sign_out(self) -> None:
        from pdftranslator.modules.codex import account
        account.logout()
        self._codex_sync()

    def _codex_refresh(self) -> None:
        from pdftranslator.modules.codex import account
        from pdftranslator.utils.llm_profiles import CODEX, set_profile_value

        def done(res):
            if isinstance(res, Exception):
                self._codex_sync(self.tr('Could not list models: {}').format(res))
                return
            set_profile_value(CODEX, 'model_options', list(res))
            self._codex_sync(self.tr('{} models').format(len(res)))
        run_bg(account.models, done)


# ---- panel ---------------------------------------------------------------------------------
class ConfigPanel(QDialog):
    module_changed = Signal(str, str)
    theme_changed = Signal()
    free_vram_requested = Signal()
    cache_dir_changed = Signal(str, str)
    check_update_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('ConfigPanel')
        self.setWindowTitle(self.tr('Settings'))
        self.resize(820, 620)
        self.nav = QListWidget()
        self.nav.setFixedWidth(170)
        self.stack = QStackedWidget()
        self.general = GeneralPage()
        self.general.theme_changed.connect(self.theme_changed)
        self.general.free_vram_requested.connect(self.free_vram_requested)
        self.general.cache_dir_changed.connect(self.cache_dir_changed)
        self.general.check_update_requested.connect(self.check_update_requested)
        self._add(self.tr('General'), self.general)
        self.llm = LLMProvidersPage()
        self._add(self.tr('LLM providers'), self.llm)
        self.translator_globals = TranslatorGlobals()
        globals_of = {'textdetector': detection_globals(), 'ocr': ocr_globals(),
                      'translator': self.translator_globals}
        self.pages: Dict[str, ModulePage] = {}
        self.page_row: Dict[str, int] = {}
        for t in MODULE_TYPES:
            p = ModulePage(t, globals_of.get(t))
            p.module_changed.connect(self.module_changed)
            self.pages[t] = p
            self.page_row[t] = self._add(self.tr(MODULE_TITLES[t]), p)
            if t == 'translator':
                self.typesetting = TypesettingPage()
                self._add(self.tr('Typesetting'), self.typesetting)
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

    def _add(self, title: str, w: QWidget) -> int:
        self.nav.addItem(title)
        self.stack.addWidget(w)
        return self.nav.count() - 1

    def show_module(self, module_type: str) -> None:
        self.pages[module_type].sync()
        self.nav.setCurrentRow(self.page_row[module_type])
        self.show()
        self.raise_()

    def show_general(self) -> None:
        self.nav.setCurrentRow(0)
        self.show()
        self.raise_()

    def sync(self) -> None:
        for p in self.pages.values():
            p.sync()
        self.translator_globals.sync()
        self.general.sync_theme()

    def done(self, r) -> None:
        # editors commit on focus-out; make sure the last one did before saving
        fw = self.focusWidget()
        if isinstance(fw, QLineEdit):
            fw.editingFinished.emit()
        pcfg.save()
        super().done(r)
