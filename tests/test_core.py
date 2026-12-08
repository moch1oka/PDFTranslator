"""Core unit tests (doc 02 test plan): textlayer, merge, geometry, pitch, fit, patcher.

Run: python -X utf8 -m pytest tests -q   (test PDFs come from tests/gen_test_pdfs.py)
"""
import os
import os.path as osp
import shutil
import sys

import pymupdf as fitz
import pytest

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)

from pdftranslator.pdf import geometry  # noqa: E402
from pdftranslator.pdf.textlayer import blocks_from_text_layer, extract_lines  # noqa: E402
from pdftranslator.textfit.fit import FitOptions, fit_page  # noqa: E402
from pdftranslator.textfit.metrics import resolve_font_path  # noqa: E402
from pdftranslator.textfit.pitch import min_line_spacing  # noqa: E402
from pdftranslator.utils.project_patcher import BlockPatch, ProjectPatcher  # noqa: E402
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans  # noqa: E402
from pdftranslator.utils.textblock import PdfTextBlock, merge_detections, normalize_text  # noqa: E402

DATA = osp.join(ROOT, 'tests', 'data')


@pytest.fixture(scope='session', autouse=True)
def test_pdfs():
    if not osp.exists(osp.join(DATA, 't7_fit.pdf')):
        import subprocess
        subprocess.check_call([sys.executable, osp.join(ROOT, 'tests', 'gen_test_pdfs.py')])


def _copy(tmp_path, name):
    dst = tmp_path / name
    shutil.copyfile(osp.join(DATA, name), dst)
    return str(dst)


# ---- textlayer -------------------------------------------------------------
def test_normalize_text():
    assert normalize_text('a\xa0b') == 'a b'
    assert normalize_text('é') == 'é'  # NFC


def test_hidden_and_visible_lines():
    doc = fitz.open(osp.join(DATA, 't2_hardsub_hidden.pdf'))
    lines = extract_lines(doc[0])
    assert lines and all(l.hidden for l in lines)
    doc = fitz.open(osp.join(DATA, 't3_softsub_bigimage.pdf'))
    lines = extract_lines(doc[0])
    assert lines and not any(l.hidden for l in lines)


def test_align_detection():
    doc = fitz.open(osp.join(DATA, 't6_align.pdf'))
    aligns = sorted(b.align for b in blocks_from_text_layer(doc[0], 0, [], 'test'))
    for a in ('center', 'right'):
        assert a in aligns
    assert 'left' in aligns


def test_sideways_text_block():
    """Latin text drawn sideways is a rotated horizontal block (angle), not stacked 'v' text
    (direction 'v' stays for wmode-1 vertical writing / user choice)."""
    doc = fitz.open(osp.join(DATA, 't5_vertical.pdf'))
    blocks = blocks_from_text_layer(doc[0], 0, [], 'test')
    assert sorted((b.direction, b.angle) for b in blocks) == [('h', 0), ('h', 270)]
    side = next(b for b in blocks if b.angle == 270)
    assert side.font_size == 18 and side.text == ['VERTICAL TITLE']


# ---- rotated pages ----------------------------------------------------------------
def test_rotation_frames_roundtrip():
    from pdftranslator.pdf.rotation import from_frame, to_frame
    r = [100.0, 200.0, 150.0, 260.0]
    for a in (0, 90, 180, 270):
        f = to_frame(r, 595, 842, a)
        assert from_frame(f, 595, 842, a) == pytest.approx(r)
    # frame of /Rotate 90 == PyMuPDF's displayed coordinates
    page = fitz.open().new_page(width=595, height=842)
    page.set_rotation(90)
    disp = (fitz.Rect(r) * page.rotation_matrix).normalize()
    assert to_frame(r, 595, 842, 90) == pytest.approx(list(disp))


def test_rotated_page_textlayer_fit_render(tmp_path):
    """t10: /Rotate 90 page that displays upright. Blocks get angle 90, fit works in the
    frame, the output keeps the text direction and position."""
    import shutil
    from pdftranslator.pdf.renderer import render_pdf
    from pdftranslator.textfit.fit import FitOptions, fit_page
    from pdftranslator.utils.proj_pdftrans import ProjPdfTrans
    dst = tmp_path / 't10.pdf'
    shutil.copyfile(osp.join(DATA, 't10_rotated_upright.pdf'), dst)
    proj = ProjPdfTrans().load(str(dst))
    page = proj.doc.page(0)
    blocks = blocks_from_text_layer(page, 0, [], 'test')
    assert {b.angle for b in blocks} == {90}
    heading = min(blocks, key=lambda b: len(b.text[0]))
    assert heading.font_size == 18
    heading.align = 'center'      # one line: alignment is not measurable, set it like a user would
    for b in blocks:
        b.translation = ' '.join(b.text)
    heading.translation = 'Tiêu đề thẳng đứng trên một trang đã được xoay chín mươi độ'
    W, H = proj.page(0).size_pt
    r = fit_page(blocks, [], FitOptions(W, H))
    assert heading.id in r.fitted
    # widened along the text (page y in unrotated space), centred, never shrunk in size
    o = heading.orig_xyxy
    assert heading.xyxy[3] - heading.xyxy[1] > o[3] - o[1] + 10
    assert abs((heading.xyxy[1] + heading.xyxy[3]) - (o[1] + o[3])) < 2
    assert heading.font_size == 18
    proj.page(0).blocks = blocks
    out = render_pdf(proj, str(tmp_path / 'out.pdf'))
    od = fitz.open(out['output'])
    lines = [(l['dir'], ''.join(s['text'] for s in l['spans']), l['bbox'])
             for b in od[0].get_text('dict')['blocks'] if b['type'] == 0 for l in b['lines']]
    assert lines and all(abs(d[0]) < 1e-3 and d[1] < 0 for d, _, _ in lines)      # still runs upward
    found = [bb for d, t, bb in lines if normalize_text(t).startswith(normalize_text('Tiêu đề'))]
    assert found, lines
    tl = found[0]
    assert heading.xyxy[0] - 1 <= tl[0] and tl[2] <= heading.xyxy[2] + 1          # inside the box
    assert heading.xyxy[1] - 1 <= tl[1] and tl[3] <= heading.xyxy[3] + 1


# ---- merge -------------------------------------------------------------------
def test_merge_detections_iou_contain_union():
    a = PdfTextBlock([0, 0, 100, 20], source='pdf_hidden')
    b = PdfTextBlock([0, 30, 100, 50], source='pdf_hidden')
    dup_iou = PdfTextBlock([1, 1, 99, 21])
    dup_contained = PdfTextBlock([10, 5, 50, 15])
    dup_union = PdfTextBlock([0, 0, 100, 50])     # spans a+b, 80% covered together
    new = PdfTextBlock([0, 200, 50, 220])
    out = merge_detections([a, b], [dup_iou, dup_contained, dup_union, new])
    ids = {x.id for x in out}
    assert ids == {a.id, b.id, new.id}
    assert out[0] is a  # existing kept untouched, sorted top->bottom


# ---- geometry -----------------------------------------------------------------
def test_geometry_roundtrip():
    tr = (200.0, 0.0, 0.0, 100.0, 50.0, 60.0)  # 200x100 pt placement at (50,60)
    size = (400, 200)
    pt = geometry.img_rect_to_pt(tr, size, [100, 50, 300, 150])
    assert pt == pytest.approx([100, 85, 200, 135])
    assert geometry.pt_rect_to_img_px(tr, size, pt) == [100, 50, 300, 150]
    assert geometry.raster_px_to_pt(144, geometry.pt_to_raster_px(144, [10, 20, 30, 40])) == pytest.approx([10, 20, 30, 40])


def test_flipped_image_geometry():
    tr = (200.0, 0.0, 0.0, -100.0, 50.0, 160.0)  # vertical flip
    pt = geometry.img_rect_to_pt(tr, (400, 200), [0, 0, 400, 100])
    assert pt == pytest.approx([50, 110, 250, 160])


# ---- pitch / fit ----------------------------------------------------------------
def test_min_line_spacing_tnr():
    ls = min_line_spacing(resolve_font_path(None, ''))
    assert 1.0 < ls < 1.3


def _blk(xyxy, text, **kw):
    b = PdfTextBlock(list(xyxy), source='pdf_text', translation=text, font_size=12, line_spacing=1.4, **kw)
    return b


def test_fit_fits_without_change():
    b = _blk([50, 50, 300, 100], 'Ngắn')
    r = fit_page([b], [], FitOptions(595, 842))
    assert b.id in r.fitted and b.xyxy == [50, 50, 300, 100] and b.font_size == 12


def test_fit_widen_then_spacing_then_push():
    long = 'Một đoạn văn bản tiếng Việt khá dài để kiểm tra bước dàn chữ. ' * 3
    a = _blk([50, 50, 200, 80], long)
    below = _blk([50, 90, 200, 110], '')
    r = fit_page([a, below], [], FitOptions(595, 842))
    assert a.id in r.fitted
    assert a.font_size == 12                      # never shrinks font
    assert a.xyxy[2] > 200                        # widened
    assert below.xyxy[1] >= a.xyxy[3] - 1e-6      # pushed down, no overlap


def _lines(b):
    from pdftranslator.textfit.fit import layout_for_block
    return layout_for_block(b).lines


LABEL = 'Động mạch vành chính bên trái'


def test_fit_widens_only_as_needed():
    """Widening keeps the box height (2 lines) instead of jumping to one long line."""
    b = _blk([50, 50, 110, 82], LABEL)
    r = fit_page([b], [], FitOptions(595, 842))
    assert b.id in r.fitted and len(_lines(b)) == 2
    assert b.xyxy[1] == 50 and b.xyxy[3] == 82 and 60 < b.xyxy[2] - b.xyxy[0] < 110


def test_fit_label_shrinks_spacing_before_widening():
    """A figure label a little too tall keeps its width; the line spacing gives."""
    img = {'xref': 1, 'bbox': [40, 40, 400, 400]}
    b = _blk([100, 100, 160, 124], 'Động mạch vành phải')
    assert len(_lines(b)) == 2
    r = fit_page([b], [img], FitOptions(595, 842))
    assert b.id in r.fitted
    assert b.xyxy[0] == 100 and b.xyxy[2] == 160 and len(_lines(b)) == 2
    assert b.line_spacing < 1.4 and b.font_size == 12


def test_fit_label_stays_on_figure():
    """A label near the image edge grows down inside the image rather than out of it, even
    when a previous fit left it sticking out (children are found from the original box)."""
    img = {'xref': 1, 'bbox': [40, 40, 300, 300]}
    b = _blk([230, 100, 290, 132], LABEL)
    b.xyxy = [230, 100, 500, 132]                 # stale result of an earlier fit
    b.orig_xyxy = [230, 100, 290, 132]
    r = fit_page([b], [img], FitOptions(595, 842))
    assert b.id in r.fitted
    assert b.xyxy[0] == 230 and b.xyxy[2] <= 300 and b.xyxy[3] > 132
    assert len(_lines(b)) == 3 and img.get('moved_to') is None


def test_fit_revert_when_out_of_page():
    huge = 'Chữ ' * 4000
    a = _blk([50, 700, 300, 720], huge)
    other = _blk([50, 730, 300, 760], 'x')
    before = (list(a.xyxy), list(other.xyxy), a.line_spacing)
    r = fit_page([a, other], [], FitOptions(595, 842))
    assert a.id in r.reverted
    assert (a.xyxy, other.xyxy, a.line_spacing) == before   # chain reverted too
    assert a.caution and a.caution['code'] == 'fit_overflow'


def test_fit_locked_block_not_moved():
    a = _blk([50, 50, 200, 80], 'Một đoạn văn bản tiếng Việt khá dài để kiểm tra. ' * 6)
    lk = _blk([50, 90, 545, 110], 'khóa', locked=True)
    r = fit_page([a, lk], [], FitOptions(595, 842))
    assert lk.xyxy == [50, 90, 545, 110]
    # nothing below may move: the box grows upwards into the free space instead
    assert a.id in r.fitted and a.xyxy[1] < 50 and a.xyxy[3] <= 90


def test_fit_locked_block_no_room_above():
    a = _blk([50, 20, 200, 50], 'Một đoạn văn bản tiếng Việt khá dài để kiểm tra. ' * 6)
    lk = _blk([50, 60, 545, 80], 'khóa', locked=True)
    r = fit_page([a, lk], [], FitOptions(595, 842))
    assert lk.xyxy == [50, 60, 545, 80]
    assert a.id in r.reverted


# ---- project / patcher -------------------------------------------------------------
def test_project_save_load_and_patcher(tmp_path):
    pdf = _copy(tmp_path, 't3_softsub_bigimage.pdf')
    proj = ProjPdfTrans().load(pdf)
    page = proj.page(0)
    page.blocks = blocks_from_text_layer(proj.doc.page(0), 0, proj.doc.images(0), 'pdftextlayer')
    b0, b1 = page.blocks[0], page.blocks[1]
    b1.locked = True
    proj.save()
    patcher = ProjectPatcher(proj)
    res = patcher.apply([
        BlockPatch(0, b0.id, 'translation', 'Xin chào'),
        BlockPatch(0, b0.id, 'align', 'diagonal'),          # invalid value
        BlockPatch(0, b0.id, 'source', 'image'),            # not whitelisted
        BlockPatch(0, 'nope', 'translation', 'x'),          # bad id
        BlockPatch(0, b1.id, 'translation', 'x'),           # locked
        BlockPatch(0, b0.id, 'xyxy', [0, 0, 9999, 10]),     # outside page
    ])
    assert len(res['applied']) == 1 and len(res['rejected']) == 5
    assert patcher.last_backup and osp.exists(patcher.last_backup)
    again = ProjPdfTrans().load(pdf)
    assert again.page(0).block_by_id(b0.id).translation == 'Xin chào'
    # undo = restore the backup taken before the patch
    again.restore_backup(patcher.last_backup)
    assert again.page(0).block_by_id(b0.id).translation == ''
    proj.doc.close(); again.doc.close()
