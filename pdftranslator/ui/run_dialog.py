"""Run pipeline dialog (BT ``RunPipelineDialog``): choose steps, page range and options,
then RUN (all selected steps again) or CONTINUE (skip steps a page already finished)."""
from __future__ import annotations

from typing import Optional

from qtpy.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                            QPushButton, QRadioButton, QSpinBox, QVBoxLayout)

from pdftranslator.pipeline import STEPS, RunOptions
from pdftranslator.utils.config import pcfg

STEP_LABELS = {'detect': 'Text detection', 'ocr': 'OCR', 'inpaint': 'Inpaint', 'translate': 'Translate',
               'fit': 'Fit text into boxes'}
STEP_CFG = {'detect': 'enable_detect', 'ocr': 'enable_ocr', 'inpaint': 'enable_inpaint',
            'translate': 'enable_translate', 'fit': 'enable_fit'}


class RunPipelineDialog(QDialog):
    def __init__(self, page_count: int, current_page: int, parent=None):
        super().__init__(parent)
        self.setObjectName('RunPipelineDialog')
        self.setWindowTitle(self.tr('Run pipeline'))
        self.result_opts: Optional[RunOptions] = None
        m = pcfg.module

        steps = QGroupBox(self.tr('Steps'))
        sl = QVBoxLayout(steps)
        self.step_checks = {}
        for s in STEPS:
            c = QCheckBox(self.tr(STEP_LABELS[s]))
            c.setChecked(bool(getattr(m, STEP_CFG[s])))
            self.step_checks[s] = c
            sl.addWidget(c)

        rng = QGroupBox(self.tr('Pages'))
        g = QGridLayout(rng)
        self.r_all = QRadioButton(self.tr('All pages ({})').format(page_count))
        self.r_cur = QRadioButton(self.tr('Current page ({})').format(current_page + 1))
        self.r_range = QRadioButton(self.tr('From'))
        grp = QButtonGroup(self)
        for r in (self.r_all, self.r_cur, self.r_range):
            grp.addButton(r)
        self.r_all.setChecked(True)
        self.p_from = QSpinBox(); self.p_from.setRange(1, page_count); self.p_from.setValue(current_page + 1)
        self.p_to = QSpinBox(); self.p_to.setRange(1, page_count); self.p_to.setValue(page_count)
        g.addWidget(self.r_all, 0, 0, 1, 4)
        g.addWidget(self.r_cur, 1, 0, 1, 4)
        g.addWidget(self.r_range, 2, 0)
        g.addWidget(self.p_from, 2, 1)
        g.addWidget(QLabel(self.tr('to')), 2, 2)
        g.addWidget(self.p_to, 2, 3)

        opt = QGroupBox(self.tr('Options'))
        ol = QVBoxLayout(opt)
        self.keep = QCheckBox(self.tr('Keep existing boxes (add only new, non-duplicate boxes)'))
        self.keep.setChecked(m.keep_existing_blocks)
        self.force_ocr = QCheckBox(self.tr('OCR boxes that already have text'))
        self.force_ocr.setChecked(m.force_ocr)
        self.full_page = QCheckBox(self.tr('Run the raster detector on the whole page (not only images)'))
        self.full_page.setChecked(m.full_page_raster)
        for w in (self.keep, self.force_ocr, self.full_page):
            ol.addWidget(w)

        mods = QLabel(self.tr('Modules: {}').format(' · '.join(
            f'{t}={pcfg.module.get_selected(t)}' for t in ('textdetector', 'ocr', 'inpainter', 'translator'))))
        mods.setWordWrap(True)

        self.run_btn = QPushButton(self.tr('RUN'))
        self.run_btn.setToolTip(self.tr('Run every selected step on the chosen pages'))
        self.cont_btn = QPushButton(self.tr('CONTINUE'))
        self.cont_btn.setToolTip(self.tr('Skip steps a page has already finished'))
        cancel = QPushButton(self.tr('Cancel'))
        self.run_btn.clicked.connect(lambda: self._accept(False))
        self.cont_btn.clicked.connect(lambda: self._accept(True))
        cancel.clicked.connect(self.reject)
        bl = QHBoxLayout(); bl.addStretch(); bl.addWidget(self.run_btn); bl.addWidget(self.cont_btn); bl.addWidget(cancel)

        lay = QVBoxLayout(self)
        top = QHBoxLayout(); top.addWidget(steps); top.addWidget(rng)
        lay.addLayout(top)
        lay.addWidget(opt)
        lay.addWidget(mods)
        lay.addLayout(bl)
        self.page_count, self.current_page = page_count, current_page

    def pages(self):
        if self.r_cur.isChecked():
            return [self.current_page]
        if self.r_range.isChecked():
            a, b = sorted((self.p_from.value(), self.p_to.value()))
            return list(range(a - 1, b))
        return None

    def _accept(self, continue_mode: bool) -> None:
        m = pcfg.module
        for s, c in self.step_checks.items():
            setattr(m, STEP_CFG[s], c.isChecked())
        m.keep_existing_blocks = self.keep.isChecked()
        m.force_ocr = self.force_ocr.isChecked()
        m.full_page_raster = self.full_page.isChecked()
        self.result_opts = RunOptions.from_config(pages=self.pages(), continue_mode=continue_mode)
        pcfg.save()
        self.accept()
