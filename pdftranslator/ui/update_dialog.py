"""Update dialog (BT ``ui/update_dialog.py``, slim): checks the fork set in Settings > General
in the background, lists what is new (commits or release notes) and installs it."""
from __future__ import annotations

from qtpy.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from pdftranslator.utils.config import pcfg

from .configpanel import run_bg


class UpdateDialog(QDialog):
    def __init__(self, parent=None, info=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr('Updates'))
        self.resize(560, 380)
        self.info = info
        self.head = QLabel(self.tr('Checking {} ({})…').format(pcfg.update.fork, pcfg.update.branch))
        self.head.setWordWrap(True)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.update_btn = QPushButton(self.tr('Update'))
        self.update_btn.setEnabled(False)
        self.update_btn.clicked.connect(self._apply)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.addButton(self.update_btn, QDialogButtonBox.ButtonRole.ActionRole)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.head)
        lay.addWidget(self.text, 1)
        lay.addWidget(bb)
        if info is None:
            from pdftranslator.utils import updater
            run_bg(lambda: updater.check(pcfg.update.fork, pcfg.update.branch), self._show)
        else:
            self._show(info)

    def _show(self, info) -> None:
        if isinstance(info, Exception):
            self.head.setText(self.tr('Update check failed: {}').format(info))
            return
        self.info = info
        how = self.tr('git') if info.method == 'git' else self.tr('GitHub release')
        if info.available:
            self.head.setText(self.tr('Update available ({}): {} → {}').format(how, info.current, info.latest))
        elif info.error:
            self.head.setText(self.tr('Update check failed: {}').format(info.error))
        else:
            self.head.setText(self.tr('PDF Translator {} is up to date ({}, {}).').format(
                info.current, pcfg.update.fork, pcfg.update.branch))
        if info.available and info.error:
            self.text.setPlainText(info.error + '\n\n' + '\n'.join(info.notes))
        else:
            self.text.setPlainText('\n'.join(info.notes))
        self.update_btn.setEnabled(bool(info.available and not info.error))

    def _log(self, line: str) -> None:
        self.text.appendPlainText(line)

    def _apply(self) -> None:
        from pdftranslator.utils import updater
        self.update_btn.setEnabled(False)
        self.text.setPlainText(self.tr('Updating…'))
        lines = []

        def done(res):
            self.text.appendPlainText('\n'.join(lines))
            if isinstance(res, Exception):
                self.head.setText(self.tr('Update failed: {}').format(res))
                self.update_btn.setEnabled(True)
            else:
                self.head.setText(str(res))
        run_bg(lambda: updater.apply(self.info, pcfg.update.fork, pcfg.update.branch, log=lines.append), done)
