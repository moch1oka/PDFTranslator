"""Text already in the target language is left as it is (not erased, not re-drawn)."""
import os
import os.path as osp
import sys

import pymupdf as fitz
import pytest

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from pdftranslator.pipeline import Pipeline, RunOptions  # noqa: E402
from pdftranslator.utils.config import pcfg  # noqa: E402
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans  # noqa: E402

FONT = r'C:\Windows\Fonts\times.ttf' if os.name == 'nt' else '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
VI = 'Ống thông tĩnh mạch trung ương đặt qua đường dưới đòn.'
EN = 'Internal jugular vein and subclavian vein.'
GARBLED = '- quay -J I'  # broken OCR of a Vietnamese label: not "translated" on a Vietnamese page


@pytest.fixture
def mixed_pdf(tmp_path):
    if not osp.exists(FONT):
        pytest.skip('Times New Roman not installed')
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_font(fontname='tnr', fontfile=FONT)
    page.insert_text((40, 60), VI, fontname='tnr', fontsize=11)
    page.insert_text((40, 160), EN, fontname='tnr', fontsize=11)
    page.insert_text((40, 260), GARBLED, fontname='tnr', fontsize=11)
    path = tmp_path / 'mixed.pdf'
    doc.save(path)
    return path


def _run(path, keep):
    old = (pcfg.module.textdetector, pcfg.module.ocr, pcfg.module.translator, pcfg.module.keep_target_language)
    try:
        pcfg.module.textdetector, pcfg.module.ocr, pcfg.module.translator = 'pdftextlayer', 'none_ocr', 'copy_source'
        pcfg.module.keep_target_language = keep
        proj = ProjPdfTrans().load(str(path))
        pipe = Pipeline(proj)
        res = pipe.run(RunOptions())
        assert not res['errors'], res['errors']
        qc = pipe.run_qc(proj.page_keys())
        return proj, pipe.render(), qc
    finally:
        pcfg.module.textdetector, pcfg.module.ocr, pcfg.module.translator, pcfg.module.keep_target_language = old


def _block(proj, start):
    return next(b for b in proj.page(0).blocks if b.translation_input().startswith(start))


def test_vietnamese_text_is_kept(mixed_pdf):
    proj, out, qc = _run(mixed_pdf, keep=True)
    vi, en = _block(proj, 'Ống'), _block(proj, 'Internal')
    assert vi.keep_original == 'auto' and vi.translation == '' and vi.caution is None
    assert en.keep_original == '' and en.translation
    garbled = next(b for b in proj.page(0).blocks if 'quay' in b.translation_input())
    assert garbled.keep_original == 'auto' and garbled.translation == ''
    # the kept line is still the original vector text at its place, in its original font
    page = fitz.open(out)[0]
    spans = [s for b in page.get_text('dict')['blocks'] for ln in b.get('lines', []) for s in ln['spans']]
    kept = [s for s in spans if s['text'].startswith('Ống')]
    assert len(kept) == 1
    assert abs(kept[0]['origin'][1] - 60) < 1
    assert not any('chưa dịch' in r for r in qc['report'])


def test_keep_can_be_turned_off(mixed_pdf):
    proj, _, _ = _run(mixed_pdf, keep=False)
    assert _block(proj, 'Ống').keep_original == '' and _block(proj, 'Ống').translation


def test_short_table_cells_option(mixed_pdf):
    proj, _, _ = _run(mixed_pdf, keep=True)
    en = _block(proj, 'Internal')
    en.text, en.role = ['saw'], 'table_cell'
    old = pcfg.module.keep_short_table_cells, pcfg.module.keep_target_language
    try:
        pcfg.module.keep_target_language = False  # only the table rule decides here
        pcfg.module.keep_short_table_cells = False
        Pipeline(proj).mark_keep_original(0)
        assert en.keep_original == ''
        pcfg.module.keep_short_table_cells = True
        Pipeline(proj).mark_keep_original(0)
        assert en.keep_original == 'auto'
    finally:
        pcfg.module.keep_short_table_cells, pcfg.module.keep_target_language = old


def test_kept_image_text_drops_old_inpainted_copy(tmp_path):
    """Keeping the only text of an image must bring the original pixels back (no stale copy)."""
    import shutil
    from pdftranslator.modules import build_module
    src = osp.join(osp.dirname(osp.abspath(__file__)), 'data', 't1_hardsub_plain.pdf')
    if not osp.exists(src):
        pytest.skip('test data missing')
    dst = tmp_path / 't1.pdf'
    shutil.copyfile(src, dst)
    old = (pcfg.module.textdetector, pcfg.module.ocr)
    try:
        pcfg.module.textdetector, pcfg.module.ocr = 'opencv_text', 'none_ocr'
        proj = ProjPdfTrans().load(str(dst))
        Pipeline(proj).run(RunOptions(steps={'detect': True, 'ocr': False, 'inpaint': False, 'translate': False,
                                             'fit': False}))
    finally:
        pcfg.module.textdetector, pcfg.module.ocr = old
    blk = next(b for b in proj.page(0).blocks if b.source == 'image')
    blk.set_ocr_lines(['Hello world'] * len(blk.lines))
    inp = build_module('inpainter', 'opencv-tela')
    assert inp.inpaint_page(proj, 0) == 1 and proj.page(0).images[0].get('inpainted')
    blk.keep_original = 'user'
    assert inp.inpaint_page(proj, 0) == 0
    assert not proj.page(0).images[0].get('inpainted')


def test_hand_set_flag_survives(mixed_pdf):
    proj, _, _ = _run(mixed_pdf, keep=True)
    en = _block(proj, 'Internal')
    en.keep_original = 'user'
    Pipeline(proj).run(RunOptions(steps={'detect': False, 'ocr': False, 'inpaint': True, 'translate': True,
                                         'fit': True}))
    assert en.keep_original == 'user' and en.translation == ''
    # 'never' (unticked by hand) beats the automatic check
    vi = _block(proj, 'Ống')
    vi.keep_original = 'never'
    Pipeline(proj).run(RunOptions(steps={'detect': False, 'ocr': False, 'inpaint': False, 'translate': True,
                                         'fit': True}))
    assert vi.keep_original == 'never' and vi.translation
