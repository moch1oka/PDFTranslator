"""PDF cache (pdf/cache.py): extraction, reopen without work, refresh of changed pages only."""
import json
import os
import os.path as osp
import time

import pymupdf as fitz

from pdftranslator.pdf.cache import PdfCache, cache_name, clear_cache
from pdftranslator.pdf.textlayer import blocks_from_text_layer


def _make_pdf(path, n=4, text='Hello page'):
    doc = fitz.open()
    for i in range(n):
        p = doc.new_page(width=300, height=400)
        p.insert_text((40, 60), f'{text} {i + 1}', fontsize=14)
        p.insert_link({'kind': fitz.LINK_URI, 'from': fitz.Rect(40, 80, 120, 95), 'uri': 'https://example.org'})
    doc.save(path)
    doc.close()


def test_extract_and_reopen(tmp_path):
    pdf = str(tmp_path / 'a.pdf')
    _make_pdf(pdf)
    root = str(tmp_path / 'cache')
    c = PdfCache(pdf, root, dpi=72).open()
    assert c.stale == [0, 1, 2, 3]
    assert osp.basename(c.dir) == cache_name(pdf)
    done = []
    c.extract(on_page=done.append, workers=2)
    assert sorted(done) == [0, 1, 2, 3] and c.stale == []
    for i in range(4):
        assert c.has_raster(i) and osp.exists(c.thumb_jpg(i))
        m = c.meta(i)
        assert m['size_pt'] == [300.0, 400.0] and m['rotation'] == 0 and len(m['links']) == 1
    info = json.load(open(osp.join(c.dir, 'info.json'), encoding='utf8'))
    assert info['page_count'] == 4 and all(info['pages']) and len(info['md5_head']) == 32

    c2 = PdfCache(pdf, root, dpi=72).open()       # same file: nothing to do
    assert c2.stale == [] and c2.changed_pages == []

    c3 = PdfCache(pdf, root, dpi=96).open()       # other DPI: every raster again
    assert c3.stale == [0, 1, 2, 3]


def test_cached_text_dict_gives_same_blocks(tmp_path):
    pdf = str(tmp_path / 'a.pdf')
    _make_pdf(pdf, 2)
    c = PdfCache(pdf, str(tmp_path / 'cache'), dpi=72).open()
    c.extract(workers=1)
    doc = fitz.open(pdf)
    for i in range(2):
        live = blocks_from_text_layer(doc[i], i, [], 'pdf_text_layer')
        cached = blocks_from_text_layer(doc[i], i, [], 'pdf_text_layer', text_dict=c.objects(i)['text'])
        assert live
        assert [b.text for b in live] == [b.text for b in cached]
        assert [b.xyxy for b in live] == [b.xyxy for b in cached]


def test_changed_page_is_refreshed(tmp_path):
    pdf = str(tmp_path / 'a.pdf')
    _make_pdf(pdf, 3)
    root = str(tmp_path / 'cache')
    c = PdfCache(pdf, root, dpi=72).open()
    c.extract(workers=1)
    os.makedirs(c.masks_dir, exist_ok=True)
    keep, drop = osp.join(c.masks_dir, 'p0_x5_o0.png'), osp.join(c.masks_dir, 'p1_x5_o0.png')
    for f in (keep, drop):
        open(f, 'wb').write(b'x')

    doc = fitz.open(pdf)
    doc[1].insert_text((40, 200), 'changed', fontsize=12)
    tmp = pdf + '.new'
    doc.save(tmp)
    doc.close()
    time.sleep(0.05)
    os.replace(tmp, pdf)

    c2 = PdfCache(pdf, root, dpi=72).open()
    assert c2.changed_pages == [1] and c2.stale == [1]
    assert osp.exists(keep) and not osp.exists(drop)   # working images of the changed page only
    c2.extract(workers=1)
    assert c2.stale == [] and 'changed' in json.dumps(c2.objects(1)['text'])


def test_clear_cache_only_removes_cache_folders(tmp_path):
    pdf = str(tmp_path / 'a.pdf')
    _make_pdf(pdf, 1)
    root = tmp_path / 'cache'
    c = PdfCache(pdf, str(root), dpi=72).open()
    c.extract(workers=1)
    other = root / 'not_a_cache'
    other.mkdir()
    clear_cache(str(root))
    assert not osp.exists(c.dir) and other.exists()
