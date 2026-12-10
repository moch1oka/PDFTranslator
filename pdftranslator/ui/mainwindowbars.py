"""Title bar, left bar and bottom bar (BT ``ui/mainwindowbars.py``), adapted to PDF:
open PDF instead of a folder, render PDF, quality check, and a module selector for each of
the five module types (detector, OCR, inpaint, translator, quality checker)."""
from __future__ import annotations

import os.path as osp
from typing import List

from qtpy.QtCore import QEvent, QPoint, QSize, Qt, Signal
from qtpy.QtGui import QAction, QIcon, QKeySequence
from qtpy.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QMenu, QProgressBar, QPushButton,
                            QSizePolicy, QSpacerItem, QToolButton, QVBoxLayout)

from pdftranslator.modules import valid_module_keys
from pdftranslator.utils import shared
from pdftranslator.utils.config import pcfg
from pdftranslator.utils.shared import (BOTTOMBAR_HEIGHT, LEFTBAR_WIDTH, LEFTBTN_WIDTH, TITLEBAR_HEIGHT,
                                        WINDOW_BORDER_WIDTH)

from .custom_widget import Widget
from .misc import themed_icon_path
from .module_menu import ModuleMenuButton

try:
    from .framelesswindow import FramelessMoveResize
except Exception:  # pywin32 missing etc.: native frame fallback
    FramelessMoveResize = None


class ShowPageListChecker(QCheckBox):
    ...


class OpenBtn(QToolButton):
    ...


class TitleBarToolBtn(QToolButton):
    pass


class StateChecker(QCheckBox):
    checked = Signal(str)
    unchecked = Signal(str)

    def __init__(self, checker_type: str, uncheckable: bool = False, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.checker_type = checker_type
        self.uncheckable = uncheckable

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.isChecked():
                self.setChecked(True)
            elif self.uncheckable:
                self.setChecked(False)

    def setChecked(self, check: bool) -> None:
        state = self.isChecked()
        super().setChecked(check)
        if state != check:
            (self.checked if check else self.unchecked).emit(self.checker_type)


def _action(parent, text: str, shortcut=None) -> QAction:
    a = QAction(text, parent)
    if shortcut is not None:
        a.setShortcut(QKeySequence(shortcut))
    return a


class LeftBar(Widget):
    open_pdf = Signal(str)
    configChecked = Signal()
    run_clicked = Signal()

    def __init__(self, mainwindow, *args, **kwargs) -> None:
        super().__init__(mainwindow, *args, **kwargs)
        self.mainwindow = mainwindow
        self.recent: List[str] = []
        padding = (LEFTBAR_WIDTH - LEFTBTN_WIDTH) // 2
        self.setFixedWidth(LEFTBAR_WIDTH)

        self.showPageListLabel = ShowPageListChecker()
        self.showPageListLabel.setObjectName('ShowPageListChecker')
        self.showPageListLabel.setToolTip(self.tr('Page list'))
        self.showPageListLabel.setChecked(True)

        self.configChecker = StateChecker('config', uncheckable=True)
        self.configChecker.setObjectName('ConfigChecker')
        self.configChecker.setToolTip(self.tr('Settings'))
        self.configChecker.checked.connect(self._config_checked)

        self.actionOpen = _action(self, self.tr('Open PDF ...'), QKeySequence.StandardKey.Open)
        self.actionSave = _action(self, self.tr('Save project (JSON)'), QKeySequence.StandardKey.Save)
        self.actionRender = _action(self, self.tr('Render translated PDF ...'), 'Ctrl+R')
        self.actionRenderPages = _action(self, self.tr('Render current page only ...'))
        self.actionRestoreBackup = _action(self, self.tr('Restore JSON backup ...'))
        self.actionOpenOutput = _action(self, self.tr('Open output folder'))
        self.recentMenu = QMenu(self.tr('Open recent'))

        self.openBtn = OpenBtn()
        self.openBtn.setFixedSize(LEFTBTN_WIDTH, LEFTBTN_WIDTH)
        self.openBtn.setToolTip(self.tr('File'))
        menu = QMenu(self.openBtn)
        self.recentMenu.setParent(menu, self.recentMenu.windowFlags())
        menu.addAction(self.actionOpen)
        menu.addMenu(self.recentMenu)
        menu.addSeparator()
        menu.addActions([self.actionSave, self.actionRestoreBackup])
        menu.addSeparator()
        menu.addActions([self.actionRender, self.actionRenderPages, self.actionOpenOutput])
        self.openBtn.setMenu(menu)
        self.openBtn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        self.runBtn = QToolButton(self)
        self.runBtn.setObjectName('LeftBarRunButton')
        self.runBtn.setIcon(QIcon(themed_icon_path('run.svg')))
        self.runBtn.setIconSize(QSize(LEFTBTN_WIDTH + 3, LEFTBTN_WIDTH + 3))
        self.runBtn.setFixedSize(LEFTBTN_WIDTH + 4, LEFTBTN_WIDTH + 4)
        self.runBtn.setToolTip('{} (F5)'.format(self.tr('Run pipeline')))
        self.runBtn.setShortcut(QKeySequence('F5'))
        self.runBtn.clicked.connect(self.run_clicked.emit)

        v = QVBoxLayout(self)
        v.addWidget(self.openBtn)
        v.addWidget(self.showPageListLabel)
        v.addItem(QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))
        v.addWidget(self.configChecker)
        v.addWidget(self.runBtn)
        v.setContentsMargins(padding, LEFTBTN_WIDTH // 2, padding, LEFTBTN_WIDTH // 2)
        v.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.setSpacing(LEFTBTN_WIDTH * 3 // 4)

    def _config_checked(self, _t: str) -> None:
        self.configChecked.emit()
        self.configChecker.blockSignals(True)
        self.configChecker.setChecked(False)
        self.configChecker.blockSignals(False)

    def set_recent(self, paths: List[str]) -> None:
        self.recent = [p for p in paths if p][:14]
        self.recentMenu.clear()
        for p in self.recent:
            a = QAction(p, self.recentMenu)
            a.setData(p)
            a.triggered.connect(self._recent_triggered)
            self.recentMenu.addAction(a)
        self.recentMenu.setEnabled(bool(self.recent))

    def _recent_triggered(self) -> None:
        p = self.sender().data()
        if p and osp.exists(p):
            self.open_pdf.emit(p)


class TitleBar(Widget):
    closebtn_clicked = Signal()

    def __init__(self, parent, *args, **kwargs) -> None:
        super().__init__(parent, *args, **kwargs)
        self.mainwindow = parent
        self.mainwindow.installEventFilter(self)
        self.mPos = None
        self.proj_name = ''
        self.page_name = ''
        self.save_state = ''
        self.setFixedHeight(TITLEBAR_HEIGHT)
        self.setMouseTracking(True)

        # Edit
        self.editToolBtn = TitleBarToolBtn(self); self.editToolBtn.setText(self.tr('Edit'))
        self.undoAction = _action(self, self.tr('Undo'), QKeySequence.StandardKey.Undo)
        self.redoAction = _action(self, self.tr('Redo'), QKeySequence.StandardKey.Redo)
        self.deleteAction = _action(self, self.tr('Delete selected boxes'), 'Delete')
        self.selectAllAction = _action(self, self.tr('Select all boxes'), QKeySequence.StandardKey.SelectAll)
        m = QMenu(self.editToolBtn)
        m.addActions([self.undoAction, self.redoAction])
        m.addSeparator()
        m.addActions([self.selectAllAction, self.deleteAction])
        self.editToolBtn.setMenu(m)
        self.editToolBtn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        # View
        self.viewToolBtn = TitleBarToolBtn(self); self.viewToolBtn.setText(self.tr('View'))
        self.darkModeAction = _action(self, self.tr('Dark mode'))
        self.darkModeAction.setCheckable(True)
        self.darkModeAction.setChecked(pcfg.darkmode)
        self.viewTranslatedAction = _action(self, self.tr('Show translated render'), 'Ctrl+T')
        self.viewTranslatedAction.setCheckable(True)
        self.showBoxesAction = _action(self, self.tr('Show text boxes'), 'Ctrl+B')
        self.showBoxesAction.setCheckable(True)
        self.showBoxesAction.setChecked(True)
        self.zoomInAction = _action(self, self.tr('Zoom in'), QKeySequence.StandardKey.ZoomIn)
        self.zoomOutAction = _action(self, self.tr('Zoom out'), QKeySequence.StandardKey.ZoomOut)
        self.fitWidthAction = _action(self, self.tr('Fit width'), 'Ctrl+1')
        self.fitPageAction = _action(self, self.tr('Fit page'), 'Ctrl+0')
        m = QMenu(self.viewToolBtn)
        m.addAction(self.darkModeAction)
        m.addSeparator()
        m.addActions([self.viewTranslatedAction, self.showBoxesAction])
        m.addSeparator()
        m.addActions([self.zoomInAction, self.zoomOutAction, self.fitWidthAction, self.fitPageAction])
        self.viewToolBtn.setMenu(m)
        self.viewToolBtn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        # Go
        self.goToolBtn = TitleBarToolBtn(self); self.goToolBtn.setText(self.tr('Go'))
        self.prevPageAction = _action(self, self.tr('Previous page'), 'PgUp')
        self.nextPageAction = _action(self, self.tr('Next page'), 'PgDown')
        m = QMenu(self.goToolBtn)
        m.addActions([self.prevPageAction, self.nextPageAction])
        self.goToolBtn.setMenu(m)
        self.goToolBtn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        # Tools
        self.toolsToolBtn = TitleBarToolBtn(self); self.toolsToolBtn.setText(self.tr('Tools'))
        self.qcPageAction = _action(self, self.tr('Quality check: current page'))
        self.qcAllAction = _action(self, self.tr('Quality check: all pages'))
        self.refitPageAction = _action(self, self.tr('Refit current page'))
        self.translatePageAction = _action(self, self.tr('Translate current page'))
        m = QMenu(self.toolsToolBtn)
        m.addActions([self.qcPageAction, self.qcAllAction])
        m.addSeparator()
        m.addActions([self.translatePageAction, self.refitPageAction])
        self.toolsToolBtn.setMenu(m)
        self.toolsToolBtn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        self.iconLabel = QLabel(self)
        self.iconLabel.setFixedWidth(LEFTBAR_WIDTH - 12)
        self.titleLabel = QLabel('PDF Translator')
        self.titleLabel.setObjectName('TitleLabel')
        self.titleLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)

        h = QHBoxLayout(self)
        h.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h.addWidget(self.iconLabel)
        for b in (self.editToolBtn, self.viewToolBtn, self.goToolBtn, self.toolsToolBtn):
            h.addWidget(b)
        h.addStretch()
        h.addWidget(self.titleLabel)
        h.addStretch()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.frameless = FramelessMoveResize is not None and not shared.ON_MACOS
        if self.frameless:
            self.minBtn = QPushButton(); self.minBtn.setObjectName('minBtn')
            self.minBtn.clicked.connect(self.mainwindow.showMinimized)
            self.maxBtn = QCheckBox(); self.maxBtn.setObjectName('maxBtn'); self.maxBtn.setFixedSize(48, 27)
            self.maxBtn.clicked.connect(self._toggle_max)
            self.closeBtn = QPushButton(); self.closeBtn.setObjectName('closeBtn')
            self.closeBtn.clicked.connect(self.closebtn_clicked)
            h.addWidget(self.minBtn); h.addWidget(self.maxBtn); h.addWidget(self.closeBtn)

    def _toggle_max(self) -> None:
        FramelessMoveResize.toggleMaxState(self.mainwindow)

    def eventFilter(self, obj, e):
        if obj is self.mainwindow and self.frameless and e.type() == QEvent.Type.WindowStateChange:
            self.maxBtn.setChecked(self.mainwindow.isMaximized())
            return False
        return super().eventFilter(obj, e)

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self.frameless:
            self._toggle_max()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and (self.mainwindow.isMaximized() or event.pos().y() >= WINDOW_BORDER_WIDTH):
            self.mPos = event.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self.mPos = None
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.mPos is not None and self.frameless:
            FramelessMoveResize.startSystemMove(self.window(), event.globalPosition().toPoint())

    def leaveEvent(self, e) -> None:
        self.mPos = None
        super().leaveEvent(e)

    def setTitleContent(self, proj_name: str = None, page_name: str = None, save_state: str = None) -> None:
        if proj_name is not None:
            self.proj_name = proj_name if len(proj_name) <= 50 else proj_name[:47] + '...'
        if page_name is not None:
            self.page_name = page_name
        if save_state is not None:
            self.save_state = save_state
        title = ' - '.join(x for x in (self.proj_name, self.page_name, self.save_state) if x) or 'PDF Translator'
        self.titleLabel.setText(title)


STEP_OF = {'textdetector': 'enable_detect', 'ocr': 'enable_ocr', 'inpainter': 'enable_inpaint',
           'translator': 'enable_translate'}


class ModuleSelector(Widget):
    """Bottom-bar module selector: step toggle (icon) + combobox + params button (BT
    ``ModuleSelectionWidget``: clicking the icon turns the pipeline step on / off)."""
    changed = Signal(str, str)
    params_clicked = Signal(str)
    step_toggled = Signal(str, bool)
    languages_changed = Signal()

    def __init__(self, module_type: str, title: str, icon: str, parent=None):
        super().__init__(parent)
        self.module_type = module_type
        self.title = title
        self.step_key = STEP_OF.get(module_type)
        self.icon = QToolButton()
        self.icon.setObjectName('ModuleStepToggle')
        self.icon.setIcon(QIcon(themed_icon_path(icon)))
        self.icon.setIconSize(QSize(16, 16))
        self.icon.setAutoRaise(True)
        self.icon.setCheckable(self.step_key is not None)
        self.icon.clicked.connect(self._toggle_step)
        # BT-style picker: modules, LLM providers / models, translator languages
        self.combo = ModuleMenuButton(module_type)
        self.combo.setObjectName('ModuleSelectorCombo')
        self.combo.changed.connect(lambda t, k: self.changed.emit(t, k))
        self.combo.languages_changed.connect(self.languages_changed.emit)
        self.params = QToolButton()
        self.params.setText('⚙')
        self.params.setToolTip(self.tr('{} settings').format(title))
        self.params.clicked.connect(lambda: self.params_clicked.emit(self.module_type))
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 6, 0)
        h.setSpacing(3)
        h.addWidget(self.icon)
        h.addWidget(self.combo)
        h.addWidget(self.params)
        self.sync()

    def sync(self) -> None:
        self.combo.sync()
        on = bool(getattr(pcfg.module, self.step_key)) if self.step_key else True
        self.icon.setChecked(on)
        self.combo.setEnabled(on)
        self.icon.setToolTip(self.tr('{}: {} (click to turn the step {})').format(
            self.title, self.tr('on') if on else self.tr('Disabled'), self.tr('off') if on else self.tr('on'))
            if self.step_key else self.title)

    def _toggle_step(self) -> None:
        if not self.step_key:
            return
        on = self.icon.isChecked()
        setattr(pcfg.module, self.step_key, on)
        self.sync()
        self.step_toggled.emit(self.module_type, on)



def _toggle_btn(text: str, tip: str, checked: bool, icon: str = '') -> QToolButton:
    b = QToolButton()
    b.setObjectName('BottomBarToggle')
    b.setCheckable(True)
    b.setChecked(checked)
    b.setToolTip(tip)
    if icon:
        b.setIcon(QIcon(themed_icon_path(icon)))
        b.setIconSize(QSize(18, 18))
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    b.setText(text)
    b.setAutoRaise(True)
    return b


class BottomBar(Widget):
    textblock_mode_changed = Signal(bool)
    stop_clicked = Signal()
    layers_changed = Signal()             # show boxes / translation / inpaint / mask toggled
    show_boxes_changed = Signal(bool)

    def __init__(self, mainwindow, *args, **kwargs) -> None:
        super().__init__(mainwindow, *args, **kwargs)
        self.setFixedHeight(BOTTOMBAR_HEIGHT)
        self.setMouseTracking(True)
        self.selectors = {
            'textdetector': ModuleSelector('textdetector', self.tr('Text detector'), 'textdetect_activate.svg'),
            'ocr': ModuleSelector('ocr', self.tr('OCR'), 'small_ocr.svg'),
            'inpainter': ModuleSelector('inpainter', self.tr('Inpaint'), 'drawingtools_inpaint.svg'),
            'translator': ModuleSelector('translator', self.tr('Translator'), 'bottombar_translate_activate.svg'),
            'qualitychecker': ModuleSelector('qualitychecker', self.tr('Quality checker'), 'search.svg'),
        }
        self.status = QLabel()
        self.progress = QProgressBar()
        self.progress.setFixedWidth(160)
        self.progress.setTextVisible(True)
        self.progress.hide()
        self.stopBtn = QPushButton(self.tr('Stop'))
        self.stopBtn.hide()
        self.stopBtn.clicked.connect(self.stop_clicked.emit)
        self.zoomLabel = QLabel('100%')
        # view layers (BT: text blocks / inpaint / mask toggles at the bottom right)
        self.showTransBtn = _toggle_btn(self.tr('Translation'), self.tr('Show the translations on the page (live preview)'),
                                        True, 'bottombar_translate.svg')
        self.showInpaintBtn = _toggle_btn(self.tr('Inpaint'), self.tr('Show the inpainted images'), True,
                                          'drawingtools_inpaint.svg')
        self.showMaskBtn = _toggle_btn(self.tr('Mask'), self.tr('Show the text masks used for inpainting (red)'),
                                       False, 'text-effect-alpha-mask.svg')
        self.textblockChecker = QCheckBox()   # BT's text-block toggle: box borders on / off
        self.textblockChecker.setObjectName('TextblockChecker')
        self.textblockChecker.setChecked(True)
        self.textblockChecker.setToolTip(self.tr('Show text box borders (Ctrl+B)'))
        self.textblockChecker.toggled.connect(self.show_boxes_changed.emit)
        self.drawBoxBtn = _toggle_btn('', self.tr('Box drawing mode: drag on the page to add a text box'), False,
                                      'drawingtools_shape.svg')
        self.drawBoxBtn.toggled.connect(self.textblock_mode_changed.emit)
        for b in (self.showTransBtn, self.showInpaintBtn, self.showMaskBtn):
            b.toggled.connect(lambda _=False: self.layers_changed.emit())

        h = QHBoxLayout(self)
        for s in self.selectors.values():
            h.addWidget(s)
        h.addSpacerItem(QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))
        h.addWidget(self.status)
        h.addWidget(self.progress)
        h.addWidget(self.stopBtn)
        h.addWidget(self.zoomLabel)
        for w in (self.showTransBtn, self.showInpaintBtn, self.showMaskBtn, self.drawBoxBtn, self.textblockChecker):
            h.addWidget(w)
        h.setContentsMargins(LEFTBAR_WIDTH + 8, 0, 10, WINDOW_BORDER_WIDTH)

    def sync(self) -> None:
        for s in self.selectors.values():
            s.sync()

    def set_busy(self, text: str, value: int = -1, total: int = 0) -> None:
        self.status.setText(text)
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(max(0, value))
        else:
            self.progress.setRange(0, 0)
        self.progress.show()
        self.stopBtn.show()

    def set_idle(self, text: str = '') -> None:
        self.status.setText(text)
        self.progress.hide()
        self.stopBtn.hide()
