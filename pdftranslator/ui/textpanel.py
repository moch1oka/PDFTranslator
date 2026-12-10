"""Right-side panel editing the selected block (BT ``TextPanel``: format panel + text
editors). No text effects / transforms (spec). Changes are applied as one undoable edit
(``apply_requested``) so the canvas, fit and JSON stay consistent."""
from __future__ import annotations

from typing import Dict, Optional

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QColor, QKeySequence, QShortcut
from qtpy.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                            QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QToolButton,
                            QVBoxLayout, QWidget)

from pdftranslator.utils.textblock import ALIGNS, PdfTextBlock

ALIGN_LABELS = {'left': 'Trái', 'center': 'Giữa', 'right': 'Phải', 'justify': 'Đều hai bên'}
KEEP_REASONS = {
    'auto': 'Tự động: chữ đã ở ngôn ngữ đích, không có gì để dịch, hoặc ô bảng ngắn',
    'same': 'Tự động: bản dịch giống hệt bản gốc (tên riêng, mã số)',
    'unreadable': 'Tự động: OCR đọc nhãn ra chữ vô nghĩa, giữ chữ gốc (sửa chữ gốc rồi bỏ tick để dịch)',
    'unfit': 'Tự động: bản dịch không vừa khung trong ảnh ở cỡ chữ gốc (phải bẻ giữa từ), giữ chữ gốc - sửa bản dịch ngắn lại rồi bỏ tick',
    'user': 'Bạn đã chọn giữ nguyên',
    'never': 'Bạn đã chọn luôn dịch box này (bỏ tick tự động)',
}


class TextPanel(QWidget):
    apply_requested = Signal(str, dict)   # block id, changed attributes
    refit_requested = Signal(str)
    restore_requested = Signal(str)
    translate_requested = Signal(str)
    ocr_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('TextPanel')
        self.setMinimumWidth(300)
        self.blk: Optional[PdfTextBlock] = None
        self._color = [0, 0, 0]

        self.header = QLabel(self.tr('No box selected'))
        self.header.setWordWrap(True)
        self.caution = QLabel()
        self.caution.setWordWrap(True)
        self.caution.setStyleSheet('QLabel { background: rgba(255,196,0,90); padding: 4px; border-radius: 4px; }')
        self.caution.hide()

        self.src_edit = QPlainTextEdit()
        self.src_edit.setPlaceholderText(self.tr('Source text (one line per detected line)'))
        self.trans_edit = QPlainTextEdit()
        self.trans_edit.setPlaceholderText(self.tr('Translation'))

        self.font_size = QDoubleSpinBox(); self.font_size.setRange(2, 300); self.font_size.setDecimals(2); self.font_size.setSuffix(' pt')
        self.line_spacing = QDoubleSpinBox(); self.line_spacing.setRange(0.5, 5); self.line_spacing.setDecimals(3); self.line_spacing.setSingleStep(0.01)
        self.letter_spacing = QDoubleSpinBox(); self.letter_spacing.setRange(-0.5, 3); self.letter_spacing.setDecimals(3); self.letter_spacing.setSingleStep(0.01)
        self.align = QComboBox()
        for a in ALIGNS:
            self.align.addItem(ALIGN_LABELS[a], a)
        self.direction = QComboBox(); self.direction.addItem(self.tr('Horizontal'), 'h'); self.direction.addItem(self.tr('Vertical'), 'v')
        self.bold = QCheckBox(self.tr('Bold')); self.italic = QCheckBox(self.tr('Italic'))
        self.color_btn = QToolButton(); self.color_btn.setFixedWidth(48); self.color_btn.clicked.connect(self.pick_color)
        self.font_file = QLineEdit(); self.font_file.setPlaceholderText(self.tr('Default font (Times New Roman)'))
        browse = QToolButton(); browse.setText('…'); browse.clicked.connect(self.browse_font)
        self.locked = QCheckBox(self.tr('Lock box (pipeline/QC/fit will not change it)'))
        self.keep = QCheckBox(self.tr('Keep original (not erased, not translated)'))
        self.markup = QCheckBox(self.tr('Translation is markdown (**bold**, *italic*, <u>underline</u>, colour...)'))
        self.markup.setToolTip(self.tr('Inline styles read by OCR / kept by the translator. Untick to render the text as typed.'))

        form = QFormLayout()
        form.addRow(self.tr('Font size'), self.font_size)
        form.addRow(self.tr('Line spacing'), self.line_spacing)
        form.addRow(self.tr('Letter spacing'), self.letter_spacing)
        form.addRow(self.tr('Alignment'), self.align)
        form.addRow(self.tr('Direction'), self.direction)
        style_row = QHBoxLayout(); style_row.addWidget(self.bold); style_row.addWidget(self.italic); style_row.addWidget(QLabel(self.tr('Color'))); style_row.addWidget(self.color_btn); style_row.addStretch()
        form.addRow(style_row)
        font_row = QHBoxLayout(); font_row.addWidget(self.font_file); font_row.addWidget(browse)
        form.addRow(self.tr('Font file'), font_row)

        self.apply_btn = QPushButton(self.tr('Apply (Ctrl+Enter)'))
        self.apply_btn.clicked.connect(self.emit_apply)
        self.refit_btn = QPushButton(self.tr('Refit'))
        self.refit_btn.setToolTip(self.tr('Run the fit step again for this box (wrap, widen, line spacing, push down)'))
        self.refit_btn.clicked.connect(lambda: self.blk and self.refit_requested.emit(self.blk.id))
        self.restore_btn = QPushButton(self.tr('Restore box'))
        self.restore_btn.setToolTip(self.tr('Restore the detected (original) rectangle'))
        self.restore_btn.clicked.connect(lambda: self.blk and self.restore_requested.emit(self.blk.id))
        self.translate_btn = QPushButton(self.tr('Translate box'))
        self.translate_btn.clicked.connect(lambda: self.blk and self.translate_requested.emit(self.blk.id))
        self.ocr_btn = QPushButton(self.tr('OCR box'))
        self.ocr_btn.clicked.connect(lambda: self.blk and self.ocr_requested.emit(self.blk.id))
        self.delete_btn = QPushButton(self.tr('Delete box'))
        self.delete_btn.clicked.connect(lambda: self.blk and self.delete_requested.emit(self.blk.id))
        b1 = QHBoxLayout(); b1.addWidget(self.apply_btn); b1.addWidget(self.refit_btn); b1.addWidget(self.restore_btn)
        b2 = QHBoxLayout(); b2.addWidget(self.ocr_btn); b2.addWidget(self.translate_btn); b2.addWidget(self.delete_btn)

        lay = QVBoxLayout(self)
        lay.addWidget(self.header)
        lay.addWidget(self.caution)
        lay.addWidget(QLabel(self.tr('Source')))
        lay.addWidget(self.src_edit, 2)
        lay.addWidget(QLabel(self.tr('Translation')))
        lay.addWidget(self.trans_edit, 3)
        lay.addWidget(self.markup)
        lay.addLayout(form)
        lay.addWidget(self.locked)
        lay.addWidget(self.keep)
        lay.addLayout(b1)
        lay.addLayout(b2)
        sc = QShortcut(QKeySequence('Ctrl+Return'), self)
        sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc.activated.connect(self.emit_apply)
        self.set_block(None)

    # ---- state -----------------------------------------------------------
    def set_block(self, blk: Optional[PdfTextBlock], index: int = -1) -> None:
        self.blk = blk
        enabled = blk is not None
        for w in self.findChildren(QWidget):
            if w is not self.header:
                w.setEnabled(enabled)
        if blk is None:
            self.header.setText(self.tr('No box selected. Click a box on the page; in text-box mode drag on the page to add one.'))
            self.caution.hide()
            self.src_edit.setPlainText('')
            self.trans_edit.setPlainText('')
            return
        x0, y0, x1, y1 = blk.xyxy
        self.header.setText(f'#{index + 1} · {blk.source} · {blk.det_model or "manual"} · {blk.fit_state}\n'
                            f'[{x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}] pt')
        if blk.caution:
            self.caution.setText('⚠ ' + str(blk.caution.get('message') or blk.caution.get('code')))
            self.caution.show()
        else:
            self.caution.hide()
        self.src_edit.setPlainText('\n'.join(blk.text))
        self.trans_edit.setPlainText(blk.translation)
        self.markup.setChecked(blk.markup == 'md')
        self.font_size.setValue(blk.font_size)
        self.line_spacing.setValue(blk.line_spacing)
        self.letter_spacing.setValue(blk.letter_spacing)
        self.align.setCurrentIndex(max(0, self.align.findData(blk.align)))
        self.direction.setCurrentIndex(max(0, self.direction.findData(blk.direction)))
        self.bold.setChecked(blk.bold)
        self.italic.setChecked(blk.italic)
        self._set_color(list(blk.color))
        self.font_file.setText(blk.font_file or '')
        self.locked.setChecked(blk.locked)
        self.keep.setChecked(blk.keeps_original)
        self.keep.setToolTip(KEEP_REASONS.get(blk.keep_original, ''))
        # boxes read from pixels: raster text and the hidden OCR layer of a scan (its text came
        # from some earlier OCR, often wrong); a real text layer box has exact text, nothing to read
        readable = blk.source in ('image', 'pdf_hidden')
        self.ocr_btn.setEnabled(readable)
        self.ocr_btn.setToolTip(
            self.tr('Read this box again with the OCR module chosen at the bottom') if readable
            else self.tr("This box's text comes from the PDF's text layer (exact): nothing to OCR"))

    def _set_color(self, rgb) -> None:
        self._color = [int(c) for c in rgb]
        self.color_btn.setStyleSheet('QToolButton { background: rgb(%d,%d,%d); border: 1px solid gray; }' % tuple(self._color))

    def pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(*self._color), self, self.tr('Text color'))
        if c.isValid():
            self._set_color([c.red(), c.green(), c.blue()])

    def browse_font(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, self.tr('Font file'), '', 'Fonts (*.ttf *.otf *.ttc)')
        if p:
            self.font_file.setText(p)

    def collect(self) -> Dict:
        b = self.blk
        new = {
            'text': self.src_edit.toPlainText().split('\n') if self.src_edit.toPlainText() else [],
            'translation': self.trans_edit.toPlainText().strip(),
            'markup': 'md' if self.markup.isChecked() else '',
            'font_size': round(self.font_size.value(), 2),
            'line_spacing': round(self.line_spacing.value(), 3),
            'letter_spacing': round(self.letter_spacing.value(), 3),
            'align': self.align.currentData(),
            'direction': self.direction.currentData(),
            'bold': self.bold.isChecked(),
            'italic': self.italic.isChecked(),
            'color': list(self._color),
            'font_file': self.font_file.text().strip() or None,
            'locked': self.locked.isChecked(),
            # unchanged tick keeps the automatic reason; a change by hand is remembered
            'keep_original': b.keep_original if self.keep.isChecked() == b.keeps_original
            else ('user' if self.keep.isChecked() else 'never'),
        }
        if new['keep_original'] == 'user':
            new['translation'] = ''
        if b.lines and len(new['text']) != len(b.lines):
            # keep 1-1 with detected lines (spec: OCR post-processing must not join lines)
            n = len(b.lines)
            t = new['text'] + [''] * max(0, n - len(new['text']))
            new['text'] = t[:n - 1] + [' '.join(x for x in t[n - 1:] if x)]
        tol = {'font_size': 0.006, 'line_spacing': 0.0006, 'letter_spacing': 0.0006}

        def same(k, v):  # spin boxes round; do not report rounding as an edit
            cur = getattr(b, k)
            if k in tol:
                return abs(float(cur) - float(v)) < tol[k]
            if k == 'color':
                return [int(c) for c in cur] == v
            return cur == v
        return {k: v for k, v in new.items() if not same(k, v)}

    def emit_apply(self) -> None:
        if self.blk is None:
            return
        changed = self.collect()
        if changed:
            self.apply_requested.emit(self.blk.id, changed)
