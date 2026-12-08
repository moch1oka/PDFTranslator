"""MinerU adapters against a fake HTTP server, and the mineru detector in the pipeline."""
import os.path as osp
import shutil
import sys

import pytest

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tests'))

from fake_mineru import FakeMinerU  # noqa: E402
from pdftranslator.modules import build_module  # noqa: E402
from pdftranslator.modules.textdetector.mineru import MinerUError, make_client, parse_middle  # noqa: E402
from pdftranslator.modules.textdetector.mineru.client import detect_endpoint_type  # noqa: E402
from pdftranslator.pipeline import Pipeline, RunOptions  # noqa: E402
from pdftranslator.utils.config import pcfg  # noqa: E402
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans  # noqa: E402

DATA = osp.join(ROOT, 'tests', 'data')
T3 = osp.join(DATA, 't3_softsub_bigimage.pdf')


def _n_text_blocks(mid):
    return sum(1 for b in mid['pdf_info'][0]['para_blocks'] if b['type'] == 'text')


@pytest.mark.parametrize('prefix', ['', '/v1'])
def test_local_sync(prefix):
    with FakeMinerU(prefix=prefix) as srv:
        c = make_client('local_sync', api_url=srv.url)
        assert c.health()['status'] == 'healthy'
        mid = c.parse(T3)
        assert _n_text_blocks(mid) == 3
        assert any(p == prefix + '/file_parse' for _, p in srv.calls)


def test_local_async_polls_and_key():
    with FakeMinerU(token='k123', async_polls=3) as srv:
        with pytest.raises(MinerUError, match='unauthorized'):
            make_client('local_async', api_url=srv.url, poll_interval_s=0.05).parse(T3)
        mid = make_client('local_async', api_url=srv.url, api_key='k123', poll_interval_s=0.05).parse(T3)
        assert _n_text_blocks(mid) == 3
        assert sum(1 for m, p in srv.calls if m == 'GET' and p.startswith('/tasks/') and not p.endswith('result')) >= 3


def test_cloud_v4_flow_and_chunks():
    with pytest.raises(MinerUError, match='token'):
        make_client('cloud_v4', api_url='http://x', api_key='')
    with FakeMinerU(token='tok') as srv:
        c = make_client('cloud_v4', api_url=srv.url + '/api/v4', api_key='tok', poll_interval_s=0.05)
        mid = c.parse(osp.join(DATA, 't8_shared_xref.pdf'))
        assert len(mid['pdf_info']) == 2
        # chunking: one request per page, page_idx re-based
        c = make_client('cloud_v4', api_url=srv.url + '/api/v4', api_key='tok', poll_interval_s=0.05,
                        max_pages_per_request=1)
        mid = c.parse(osp.join(DATA, 't8_shared_xref.pdf'))
        assert [p['page_idx'] for p in mid['pdf_info']] == [0, 1]
        assert sum(1 for m, _ in srv.calls if m == 'PUT') == 3


def _n_dv_text(mid):
    return sum(1 for b in mid['pages'][0]['blocks'] if b['type'] == 'text')


def test_v1_tasks_flow_auto_detect():
    with FakeMinerU(mode='v1', token='k', async_polls=2) as srv:
        assert detect_endpoint_type(srv.url, 'k') == 'local_v1'
        c = make_client('auto', api_url=srv.url, api_key='k', backend='basic', ocr_mode='txt', poll_interval_s=0.05)
        assert c.endpoint_type == 'local_v1' and c.health()['version'] == '4.3.0'
        mid = c.parse(T3)
        assert mid['schema'] == 'docvortex.middle' and _n_dv_text(mid) == 3
        req = next(iter(srv.v1_tasks.values()))['req']
        assert req['tier'] == 'basic' and req['ocr_mode'] == 'txt' and req['output_formats'] == ['default']
        assert len(req['files'][0]['sha256sum']) == 64
        assert any(m == 'PUT' and '/uploads/' in p for m, p in srv.calls)
        # api_url given with /v1 suffix works too; chunking merges docvortex pages
        mid = make_client('local_v1', api_url=srv.url + '/v1', api_key='k', poll_interval_s=0.05,
                          max_pages_per_request=1).parse(osp.join(DATA, 't8_shared_xref.pdf'))
        assert [p['page_idx'] for p in mid['pages']] == [0, 1]
        assert [p['page_idx'] for p in mid['extensions']['docvortex_layout']['pages']] == [0, 1]


def test_chunks_are_kept_and_resumed(tmp_path):
    with FakeMinerU(mode='v1', token='k', async_polls=1) as srv:
        c = make_client('local_v1', api_url=srv.url, api_key='k', poll_interval_s=0.05, max_pages_per_request=1)
        first = c.parse(osp.join(DATA, 't8_shared_xref.pdf'), chunk_dir=str(tmp_path))
        assert sorted(p.name for p in tmp_path.iterdir()) == ['p1-1.json', 'p2-2.json']
        (tmp_path / 'p2-2.json').unlink()   # as if the run stopped before the second chunk
        n_tasks = len(srv.v1_tasks)
        again = c.parse(osp.join(DATA, 't8_shared_xref.pdf'), chunk_dir=str(tmp_path))
        assert len(srv.v1_tasks) == n_tasks + 1 and again == first


@pytest.mark.parametrize('sync', [False, True])
def test_file_parse_v1_flow(sync):
    with FakeMinerU(mode='file_parse', fp_sync=sync, async_polls=2) as srv:
        assert detect_endpoint_type(srv.url) == 'file_parse_v1'
        c = make_client('auto', api_url=srv.url, backend='flash', poll_interval_s=0.05)
        assert c.endpoint_type == 'file_parse_v1'
        mid = c.parse(T3)
        assert _n_dv_text(mid) == 3
        body = next(iter(srv.fp.values()))['body']
        assert b'name="tier"' in body and b'flash' in body and b'name="file"' in body


def test_auto_detect_legacy_and_hint():
    with FakeMinerU() as srv:
        assert detect_endpoint_type(srv.url) == 'local_sync'
    with FakeMinerU(mode='v1') as srv:
        with pytest.raises(MinerUError, match='local_v1'):
            make_client('local_sync', api_url=srv.url + '/v1', timeout_s=5).parse(T3)


def test_parse_docvortex_rotated_page():
    """MinerU boxes are in the displayed page; parse_middle maps them to unrotated space."""
    import pymupdf as fitz
    from fake_mineru import build_docvortex
    from pdftranslator.modules.textdetector.detector_mineru import _derotate_fn
    from pdftranslator.pdf.textlayer import blocks_from_text_layer
    path = osp.join(DATA, 't10_rotated_upright.pdf')
    doc = fitz.open(path)
    page = doc[0]
    mid = build_docvortex(open(path, 'rb').read())
    p = parse_middle(mid, {0: (page.rect.width, page.rect.height)}, {0: _derotate_fn(page)})[0]
    tl = blocks_from_text_layer(page, 0, [], 'test')
    assert {b.angle for b in tl} == {90}
    for mb in p.text_blocks:   # every MinerU box lies on a text-layer block (3-decimal rounding ~ 1pt)
        assert any(b.xyxy[0] - 1.5 <= mb.bbox[0] and b.xyxy[1] - 1.5 <= mb.bbox[1] and
                   mb.bbox[2] <= b.xyxy[2] + 1.5 and mb.bbox[3] <= b.xyxy[3] + 1.5 for b in tl), mb.bbox
    assert len(p.image_regions) == 1


def test_unreachable_server():
    with pytest.raises(MinerUError, match='cannot reach'):
        make_client('local_sync', api_url='http://127.0.0.1:9', timeout_s=2).parse(T3)


def test_pipeline_fallback_when_mineru_fails(tmp_path):
    """MinerU down / GPU lost: the page is still detected from the text layer, with a warning;
    with fallback off the page fails with the MinerU error."""
    for fallback in (True, False):
        dst = tmp_path / f'fb{int(fallback)}.pdf'
        shutil.copyfile(osp.join(DATA, 't3_softsub_bigimage.pdf'), dst)
        pcfg.module.textdetector = 'mineru'
        pcfg.module.textdetector_params['mineru'] = {
            'endpoint_type': {'value': 'local_sync'}, 'api_url': {'value': 'http://127.0.0.1:9'},
            'timeout_s': {'value': 2}, 'fallback_on_error': {'value': fallback}}
        pcfg.module.ocr = 'none_ocr'
        pcfg.module.translator = 'copy_source'
        proj = ProjPdfTrans().load(str(dst))
        res = Pipeline(proj).run(RunOptions())
        if fallback:
            assert not res['errors'], res['errors']
            assert res['warnings'] and 'MinerU failed' in res['warnings'][0][2]
            assert [b.source for b in proj.page(0).blocks].count('pdf_text') == 3
        else:
            assert res['errors'] and 'cannot reach' in res['errors'][0][2]
            assert not res['warnings']


def test_parse_middle_scaling():
    mid = {'pdf_info': [{'page_idx': 0, 'page_size': [1190, 1684], 'para_blocks': [
        {'type': 'text', 'bbox': [119, 168, 595, 336], 'lines': []}]}]}
    p = parse_middle(mid, {0: [595, 842]})[0]
    assert p.text_blocks[0].bbox == pytest.approx([59.5, 84, 297.5, 168])


def _run(tmp_path, name, srv_url, raster='opencv_text', endpoint='local_sync'):
    dst = tmp_path / name
    shutil.copyfile(osp.join(DATA, name), dst)
    pcfg.module.textdetector = 'mineru'
    pcfg.module.textdetector_params['mineru'] = {
        'endpoint_type': {'value': endpoint}, 'api_url': {'value': srv_url},
        'raster_detector': {'value': raster}, 'poll_interval_s': {'value': 0.05}}
    pcfg.module.ocr = 'none_ocr'
    pcfg.module.translator = 'copy_source'
    proj = ProjPdfTrans().load(str(dst))
    res = Pipeline(proj).run(RunOptions())
    assert not res['errors'], res['errors']
    return proj


def test_pipeline_softsub(tmp_path):
    with FakeMinerU() as srv:
        proj = _run(tmp_path, 't3_softsub_bigimage.pdf', srv.url)
        blocks = proj.page(0).blocks
        assert [b.source for b in blocks].count('pdf_text') == 3
        assert all(b.det_model == 'mineru' for b in blocks if b.source == 'pdf_text')
        assert all(b.translation for b in blocks)
        # second run uses the cache: no new MinerU request
        n = len(srv.calls)
        Pipeline(proj).run(RunOptions())
        assert len(srv.calls) == n
        assert len(proj.page(0).blocks) == 3  # keep existing + dedup


def test_pipeline_scan_text_from_mineru(tmp_path):
    with FakeMinerU() as srv:
        proj = _run(tmp_path, 't1_hardsub_plain.pdf', srv.url)
        blocks = proj.page(0).blocks
        assert len(blocks) == 1, [(b.source, b.det_model, b.xyxy) for b in blocks]  # raster box deduped
        b = blocks[0]
        assert b.source == 'image' and b.det_model == 'mineru' and b.image_ref
        assert b.text == ['Chapter One', 'A storm was coming', 'over the quiet town.']   # lines kept 1-1
        assert proj.page(0).image_entry(b.image_ref['xref']).get('inpainted')


def test_pipeline_v1_scan_lines_split(tmp_path):
    """MinerU >= 4 has no line boxes: lines come from the raster, MinerU's words are spread
    over them (OCR disabled here), one text per line — never joined."""
    with FakeMinerU(mode='v1') as srv:
        proj = _run(tmp_path, 't1_hardsub_plain.pdf', srv.url, endpoint='auto')
        blocks = proj.page(0).blocks
        assert len(blocks) == 1, [(b.source, b.det_model, b.xyxy) for b in blocks]
        b = blocks[0]
        assert b.source == 'image' and b.det_model == 'mineru' and len(b.lines) == 3
        assert b.text == ['Chapter One', 'A storm was coming', 'over the quiet town.']


def test_pipeline_v1_rotated_page(tmp_path):
    with FakeMinerU(mode='v1') as srv:
        proj = _run(tmp_path, 't10_rotated_upright.pdf', srv.url, endpoint='auto')
        blocks = proj.page(0).blocks
        assert {b.angle for b in blocks} == {90}
        srcs = [b.source for b in blocks]   # the fake's layout splits the paragraph like PyMuPDF does
        assert srcs.count('image') == 1 and srcs.count('pdf_text') >= 2
        assert all(b.translation for b in blocks if b.source == 'pdf_text')


def test_pipeline_v1_sideways_image_text(tmp_path):
    """t9: signs upright in unrotated space, shown sideways on /Rotate 90/270 pages. The
    block angle follows the image (0), not the page rotation, and the text MinerU read
    sideways is re-read by OCR (Windows OCR when available)."""
    from pdftranslator.modules import build_module as bm
    with FakeMinerU(mode='v1') as srv:
        dst = tmp_path / 't9_rotated.pdf'
        shutil.copyfile(osp.join(DATA, 't9_rotated.pdf'), dst)
        pcfg.module.textdetector = 'mineru'
        pcfg.module.textdetector_params['mineru'] = {
            'endpoint_type': {'value': 'auto'}, 'api_url': {'value': srv.url}, 'poll_interval_s': {'value': 0.05}}
        try:
            bm('ocr', 'windows_ocr', {}).load_model()
            ocr = 'windows_ocr'
        except Exception:
            ocr = 'none_ocr'
        pcfg.module.ocr = ocr
        pcfg.module.translator = 'copy_source'
        proj = ProjPdfTrans().load(str(dst))
        res = Pipeline(proj).run(RunOptions())
        assert not res['errors'], res['errors']
        signs = [b for i in proj.page_keys() for b in proj.page(i).blocks if b.source == 'image']
        assert [b.angle for b in signs] == [0, 0] and all(len(b.lines) == 1 for b in signs)
        if ocr == 'windows_ocr':
            import re   # background stripes may add a stray ']' — compare the words
            words = [re.sub(r'[^A-Za-z ]', '', ' '.join(b.text)).strip() for b in signs]
            assert words == ['Sign on the wall', 'Second page sign'], [b.text for b in signs]

def test_detector_registered():
    det = build_module('textdetector', 'mineru', {'api_url': {'value': 'http://127.0.0.1:1'}})
    assert det.name == 'mineru' and det.get_param_value('endpoint_type') == 'auto'
    assert det.get_param_value('ocr_mode') == 'auto'
