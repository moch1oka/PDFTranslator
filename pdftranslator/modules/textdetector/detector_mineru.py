"""MinerU text detector — the first text-detection module (spec 2.1, doc 02 §5.4).

Per page:
1. MinerU result for the whole PDF (one request, cached by PDF sha256 + endpoint + backend
   in ``<name>.pdftrans/cache/mineru/``).
2. PDF text-layer lines are grouped by MinerU paragraph boxes -> ``pdf_text`` (visible) /
   ``pdf_hidden`` (invisible OCR layer). Text comes from the PDF, not from MinerU.
3. MinerU paragraphs without any PDF line (scans) -> ``image`` boxes pre-filled with
   MinerU's text, one entry per MinerU line (OCR then skips them unless forced).
4. Optional raster detector on the page's images (or the whole page raster) adds hardsub
   boxes; duplicates are dropped by ``merge_detections``.
"""
from __future__ import annotations

import json
import os
import os.path as osp
import threading
from typing import Dict, List, Optional

import numpy as np

from pdftranslator.pdf.textlayer import blocks_from_text_layer
from pdftranslator.utils.textblock import LineInfo, PdfTextBlock, intersection_area, merge_detections

from pdftranslator.pdf.rotation import angle_from_vector, from_frame, rot_px, to_frame

from .base import DetectResult, TextDetectorBase, register_textdetectors, LOGGER

_SPLIT_DPI = 200


def _rect(b):
    import pymupdf as fitz
    return fitz.Rect(b)


def _derotate_fn(page):
    """Displayed-page box -> unrotated page box (the project's canonical space)."""
    import pymupdf as fitz
    m = page.derotation_matrix

    def f(b):
        r = (fitz.Rect(b) * m).normalize()
        return [r.x0, r.y0, r.x1, r.y1]
    return f


def _split_at_valleys(counts: np.ndarray, a: int, b: int) -> List[List[int]]:
    """Rows ``a:b`` of one ink run cut where two text lines touch (a descender of one line
    reaching the capitals of the next: "Appendix 1" / "Regular and irregular verbs"): the
    run is cut at its emptiest row in the middle part when that row has under 12% of the
    run's ink peak and both parts hold a dense band (x-height) of their own.

    >>> line = [2, 30, 30, 30, 30, 30, 2]
    >>> _split_at_valleys(np.array(line + [1] + line, float), 0, 15)
    [[0, 7], [8, 15]]
    >>> _split_at_valleys(np.array(line, float), 0, 7)
    [[0, 7]]
    """
    if b - a < 8:
        return [[a, b]]
    p = counts[a:b]
    lo, hi = int(0.25 * len(p)), int(0.75 * len(p)) + 1
    k = lo + int(np.argmin(p[lo:hi]))
    peak = float(p.max())
    if peak <= 0 or p[k] >= 0.12 * peak:
        return [[a, b]]
    dense = lambda q: q.size and (q >= 0.5 * peak).sum() >= 2  # noqa: E731
    if not (dense(p[:k]) and dense(p[k + 1:])):
        return [[a, b]]
    return _split_at_valleys(counts, a, a + k) + _split_at_valleys(counts, a + k + 1, b)


def xheight_font_size(img: np.ndarray, bbox, box, dpi: float) -> Optional[float]:
    """Font size of one text line from its x-height: the longest band of rows holding at
    least 40% of the line's ink peak, over 0.48 em. Ink height alone overstates it when a
    line has brackets, slashes and descenders ("In/on/at (other uses)": 1.27 em of ink).
    ``img`` is the raster of ``bbox`` (pt), ``box`` the line (pt). None when unclear."""
    import cv2
    k = dpi / 72.0
    y0, y1 = int(round((box[1] - bbox[1]) * k)), int(round((box[3] - bbox[1]) * k))
    x0, x1 = int(round((box[0] - bbox[0]) * k)), int(round((box[2] - bbox[0]) * k))
    sub = img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if sub.size == 0 or min(sub.shape[:2]) < 4:
        return None
    gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY) if sub.ndim == 3 else sub
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if cv2.countNonZero(bw) > bw.size / 2:
        bw = 255 - bw
    p = (bw > 0).sum(axis=1)
    if p.max() <= 0:
        return None
    best = run = 0
    for v in p >= 0.4 * p.max():
        run = run + 1 if v else 0
        best = max(best, run)
    if best < 3:
        return None
    return best / k / 0.48


def split_text_lines(img: np.ndarray, bbox, dpi: float) -> List[List[float]]:
    """Horizontal text lines inside a raster crop of ``bbox`` (pt) -> line boxes in pt.

    Otsu binarisation (ink = minority class), row profile -> runs, small gaps bridged, each
    run trimmed to its ink columns. Returns [] when nothing line-like is found.
    """
    import cv2
    if img is None or img.size == 0 or min(img.shape[:2]) < 4:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if cv2.countNonZero(bw) > bw.size / 2:
        bw = 255 - bw
    ink = (bw > 0)
    h, w = ink.shape
    rows = ink.sum(axis=1) > max(1, int(0.004 * w))
    runs, y = [], 0
    while y < h:
        if rows[y]:
            y0 = y
            while y < h and rows[y]:
                y += 1
            runs.append([y0, y])
        else:
            y += 1
    if not runs:
        return []
    med = float(np.median([b - a for a, b in runs]))
    longest = max(b - a for a, b in runs)
    ref = float(np.median([b - a for a, b in runs if b - a >= 0.5 * longest]))   # a full line
    merged = [runs[0]]
    for a, b in runs[1:]:
        # i-dots, accents, broken strokes: a small run close by (two full lines stay apart)
        if a - merged[-1][1] <= max(1, 0.2 * med) and min(b - a, merged[-1][1] - merged[-1][0]) < 0.6 * ref:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    counts = ink.sum(axis=1).astype(float)
    merged = [r for a, b in merged for r in _split_at_valleys(counts, a, b)]
    med = float(np.median([b - a for a, b in merged]))
    s = 72.0 / dpi
    out = []
    for a, b in merged:
        if b - a < max(3, 0.35 * med):
            continue
        cols = np.where(ink[a:b].any(axis=0))[0]
        if cols.size == 0:
            continue
        out.append([bbox[0] + cols[0] * s, bbox[1] + a * s, bbox[0] + (cols[-1] + 1) * s, bbox[1] + b * s])
    return out


def line_shape_score(boxes: List[List[float]]) -> float:
    """How much ``boxes`` (frame space) look like text lines: median width/height, capped.
    Rows of upright text are long and flat; the same text read in the wrong orientation
    gives tall, narrow "rows" (whole columns of glyphs).

    >>> line_shape_score([[0, 0, 200, 20], [0, 30, 180, 50]]) > line_shape_score([[0, 0, 20, 200]])
    True
    >>> line_shape_score([])
    0.0
    """
    if not boxes:
        return 0.0
    r = sorted((b[2] - b[0]) / max(1e-6, b[3] - b[1]) for b in boxes)
    return float(min(r[len(r) // 2], 20.0))


def _ocr_will_run() -> bool:
    from pdftranslator.utils.config import pcfg
    m = pcfg.module
    return bool(m.enable_ocr) and m.ocr not in ('', 'none_ocr')


def distribute_words(text: str, widths: List[float]) -> List[str]:
    """Split ``text`` over lines in proportion to their widths (words are never cut).

    >>> distribute_words('Chapter One A storm was coming over the quiet town.', [300, 560, 600])
    ['Chapter One', 'A storm was coming', 'over the quiet town.']
    >>> distribute_words('one', [10, 10])
    ['one', '']
    """
    words = text.split()
    n = len(widths)
    if n <= 1:
        return [' '.join(words)] + [''] * max(0, n - 1)
    import pymupdf as fitz
    space = fitz.get_text_length(' ', fontname='tiro', fontsize=1)
    wlen = [fitz.get_text_length(w, fontname='tiro', fontsize=1) for w in words]  # Times metrics
    total_w = float(sum(widths)) or 1.0
    total_c = float(sum(wlen) + space * max(0, len(words) - 1)) or 1.0
    out, k, used = [], 0, 0.0
    for i, lw in enumerate(widths):
        if i == n - 1:
            out.append(' '.join(words[k:]))
            break
        target = used + lw / total_w * total_c
        line = []
        while k < len(words):
            cost = wlen[k] + (space if line or used else 0)
            # take the word if it ends closer to the target than leaving it does
            if line and abs(used + cost - target) >= abs(used - target):
                break
            line.append(words[k])
            used += cost
            k += 1
            if used >= target:
                break
        out.append(' '.join(line))
    return out


@register_textdetectors('mineru')
class MinerUDetector(TextDetectorBase):
    params = {
        'endpoint_type': {'type': 'selector',
                          'options': ['auto', 'local_v1', 'file_parse_v1', 'local_sync', 'local_async', 'cloud_v4'],
                          'value': 'auto', 'display_name': 'Endpoint type',
                          'description': 'auto: detect from the server; local_v1: mineru-api >= 4 (/v1/tasks); '
                                         'file_parse_v1: mineru-file-parse gateway (/v1/file_parse); '
                                         'local_sync/local_async: MinerU <= 3 (/file_parse, /tasks); '
                                         'cloud_v4: mineru.net API v4'},
        'api_url': {'type': 'editor', 'value': 'http://127.0.0.1:8000', 'display_name': 'API URL',
                    'description': 'Local/LAN mineru-api address, or https://mineru.net/api/v4 for cloud'},
        'api_key': {'type': 'secret', 'value': '', 'display_name': 'API key / token',
                    'description': 'May be empty for local servers; required by the cloud API'},
        'backend': {'type': 'editor', 'value': '', 'display_name': 'Tier / backend',
                    'description': 'Empty = server default. MinerU >= 4: flash, basic, standard, advanced. '
                                   'MinerU <= 3: pipeline, vlm-auto-engine, hybrid-auto-engine. Cloud: pipeline / vlm'},
        'ocr_mode': {'type': 'selector', 'options': ['auto', 'txt', 'ocr'], 'value': 'auto',
                     'display_name': 'OCR mode', 'description': 'auto: MinerU decides per page; txt: use the '
                     'PDF text layer; ocr: always OCR (scans, broken text layers)'},
        'lang': {'type': 'editor', 'value': 'en', 'display_name': 'Document language'},
        'timeout_s': {'value': 900, 'display_name': 'Timeout (s)'},
        'poll_interval_s': {'value': 3.0, 'display_name': 'Poll interval (s)'},
        'max_pages_per_request': {'value': 20, 'display_name': 'Pages per request (0 = whole file; cloud max 600)',
                                  'description': 'A book is sent in parts; each finished part is cached, so a '
                                                 'stopped or failed run resumes after it.'},
        'raster_detector': {'type': 'selector', 'options': ['auto', 'ctd', 'windows_ocr_text', 'opencv_text', 'none'],
                            'value': 'auto', 'display_name': 'Raster detector on images',
                            'description': 'Detector run afterwards on the page images to add hardsub text boxes. '
                                           'auto: windows_ocr_text on pages with a real text layer (figure '
                                           'labels), ctd on scanned pages; '
                                           'ctd: comic-text-detector (90 MB model), line-accurate boxes; '
                                           'windows_ocr_text: Windows OCR reads small figure labels whole '
                                           '(Windows only); opencv_text: no model, coarse boxes'},
        'include_hidden': {'type': 'checkbox', 'value': True, 'display_name': 'Include hidden (OCR) text layer'},
        'use_cache': {'type': 'checkbox', 'value': True, 'display_name': 'Reuse cached MinerU result'},
        'fallback_on_error': {'type': 'checkbox', 'value': True, 'display_name': 'Fall back if MinerU fails',
                              'description': 'When MinerU fails (server down, GPU error, timeout) still detect '
                                             'the page from the PDF text layer + raster detector, with a warning. '
                                             'Off: the page fails with the MinerU error.'},
        'default_line_spacing': 1.15,
        'description': 'MinerU layout (local or cloud) + PDF text layer + raster detector on images.',
    }
    _load_model_keys = {'_client'}

    def __init__(self, **params):
        super().__init__(**params)
        self._client = None
        self._mem: Dict[str, Dict] = {}
        self._lock = threading.Lock()
        self._raster = None

    # ---- client -------------------------------------------------------------------
    def _load_model(self):
        from .mineru import make_client
        self._client = make_client(
            self.get_param_value('endpoint_type'), api_url=self.get_param_value('api_url'),
            api_key=self.get_param_value('api_key'), backend=self.get_param_value('backend'),
            lang=self.get_param_value('lang'), timeout_s=float(self.get_param_value('timeout_s')),
            poll_interval_s=float(self.get_param_value('poll_interval_s')),
            max_pages_per_request=int(self.get_param_value('max_pages_per_request')),
            ocr_mode=self.get_param_value('ocr_mode'))

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)
        if param_key in ('endpoint_type', 'api_url', 'api_key', 'backend', 'lang', 'timeout_s',
                         'poll_interval_s', 'max_pages_per_request', 'ocr_mode'):
            self._client = None

    def set_param_value(self, param_key, param_value, convert_dtype=True):
        old = self.params.get(param_key, {}).get('value') if isinstance(self.params.get(param_key), dict) else None
        super().set_param_value(param_key, param_value, convert_dtype)
        if param_key not in ('raster_detector', 'include_hidden', 'use_cache', 'default_line_spacing',
                             'fallback_on_error') and old != param_value:
            self._client = None
            mem = getattr(self, '_mem', None)  # not set yet while __init__ applies params
            if mem:
                self._mem = {k: v for k, v in mem.items() if not k.endswith('#failed')}

    def _detect(self, img, proj=None):
        raise NotImplementedError('mineru works on PDF files (detect_page).')

    # ---- MinerU result (whole file, cached) ---------------------------------------------
    def _cache_path(self, proj) -> str:
        key = '{}_{}_{}_{}'.format(proj.pdf_sha256[:20], self.get_param_value('endpoint_type'),
                                   (self.get_param_value('backend') or 'default').replace('/', '_'),
                                   self.get_param_value('ocr_mode') or 'auto')
        return osp.join(proj.paths['cache'], 'mineru', key + '.middle.json')

    def middle(self, proj, stop_event=None) -> Dict:
        path = self._cache_path(proj)
        with self._lock:
            if path in self._mem:
                return self._mem[path]
            if self.get_param_value('use_cache') and osp.exists(path):
                try:
                    with open(path, 'r', encoding='utf8') as f:
                        self._mem[path] = json.load(f)
                    return self._mem[path]
                except Exception as e:
                    LOGGER.warning(f'Broken MinerU cache {path}: {e}; asking MinerU again.')
            if self._client is None:
                self.load_model()
            LOGGER.info(f'MinerU ({self.get_param_value("endpoint_type")}) parsing {osp.basename(proj.pdf_path)} ...')
            # finished chunks of a long book are kept, so a stopped run resumes
            mid = self._client.parse(proj.pdf_path, stop_event, chunk_dir=path[:-len('.middle.json')] + '.chunks')
            os.makedirs(osp.dirname(path), exist_ok=True)
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding='utf8') as f:
                json.dump(mid, f, ensure_ascii=False)
            os.replace(tmp, path)
            self._mem[path] = mid
            return mid

    def _pages(self, proj, stop_event):
        from .mineru import parse_middle
        mid = self.middle(proj, stop_event)
        key = self._cache_path(proj) + '#pages'
        if key not in self._mem:
            # MinerU boxes are in the displayed (/Rotate applied) page space -> unrotated space
            sizes, tfs = {}, {}
            for i in range(proj.page_count):
                pg = proj.doc.page(i)
                sizes[i] = (float(pg.rect.width), float(pg.rect.height))
                if pg.rotation:
                    tfs[i] = _derotate_fn(pg)
            self._mem[key] = parse_middle(mid, sizes, tfs)
        return self._mem[key]

    # ---- page --------------------------------------------------------------------------
    def _page_layout(self, proj, page_idx: int, stop_event, warnings: List[str]):
        """MinerU layout of one page, or None when MinerU failed and fallback is on.
        A failure is remembered for the file, so the other pages do not wait for it again."""
        fkey = self._cache_path(proj) + '#failed'
        if fkey in self._mem:
            warnings.append(self._mem[fkey])
            return None
        try:
            return self._pages(proj, stop_event).get(page_idx)
        except Exception as e:
            if (stop_event is not None and stop_event.is_set()) or not self.get_param_value('fallback_on_error'):
                raise
            msg = (f'MinerU failed ({str(e)[:200]}); used the PDF text layer + '
                   f'{self.get_param_value("raster_detector")} instead')
            LOGGER.warning(msg)
            self._mem[fkey] = msg
            warnings.append(msg)
            return None

    def detect_page(self, proj, page_idx: int, existing: List[PdfTextBlock], stop_event=None,
                    full_page_raster: bool = False) -> DetectResult:
        warnings: List[str] = []
        mp = self._page_layout(proj, page_idx, stop_event, warnings)
        page = proj.doc.page(page_idx)
        images = proj.doc.images(page_idx)
        dls = float(self.get_param_value('default_line_spacing'))
        layout_boxes = [b.bbox for b in mp.text_blocks] if mp else None
        blocks = blocks_from_text_layer(page, page_idx, images, self.name, dls, layout_boxes=layout_boxes,
                                        figure_regions=[list(r) for r in mp.image_regions] if mp else None,
                                        table_regions=[list(r) for r in mp.table_regions] if mp else None,
                                        text_dict=proj.text_dict(page_idx))
        if not self.get_param_value('include_hidden'):
            blocks = [b for b in blocks if b.source != 'pdf_hidden']
        # MinerU paragraphs that no PDF line falls into: scanned text, MinerU's own OCR
        if mp:
            for tb in mp.text_blocks:
                if not tb.text.strip():
                    continue
                area = max(1e-6, (tb.bbox[2] - tb.bbox[0]) * (tb.bbox[3] - tb.bbox[1]))
                if any(intersection_area(tb.bbox, b.xyxy) / area > 0.3 for b in blocks):
                    continue
                blocks.append(self._scan_block(tb, page_idx, proj.page(page_idx).images, dls, proj))
        if any(b.source == 'pdf_hidden' and b.role == 'figure_label' for b in blocks):
            from pdftranslator.utils.textblock import join_broken_labels
            join_broken_labels(blocks, self._doc_vocab(proj))
        self._reread_hidden_labels(proj, page_idx, blocks, warnings)
        res = DetectResult(blocks=blocks, image_regions=[list(r) for r in (mp.image_regions if mp else [])],
                           warnings=warnings)
        # raster detector for hardsub text inside images
        key = self.get_param_value('raster_detector')
        if key == 'auto':
            key = self._auto_raster_key(blocks, full_page_raster)
        if key and key != 'none' and not (stop_event is not None and stop_event.is_set()):
            try:
                det = self._raster_detector(key)
                det.load_model() if not det.all_model_loaded() else None
            except Exception as e:
                if key != 'windows_ocr_text':
                    raise
                warnings.append(f'windows_ocr_text unavailable ({e}); used ctd instead')
                det = self._raster_detector('ctd')
            sub = det.detect_page(proj, page_idx, existing + blocks, stop_event, full_page_raster=full_page_raster)
            new = list(sub.blocks)
            if not full_page_raster and mp:
                new += self._detect_vector_regions(det, proj, page_idx, mp.image_regions)
            res.blocks = merge_detections(blocks, new)
            res.masks.update(sub.masks)
        return res

    def _doc_vocab(self, proj) -> frozenset:
        """Lower-case words seen at least twice in the document's text layers: terms the body
        text also uses ("(anterior circumflex humeral artery)") are real words."""
        import re
        from collections import Counter
        from pdftranslator.utils.ocrfix import dominated_fixes
        key = self._cache_path(proj) + '#vocab'
        if key not in self._mem:
            c = Counter()
            for i in range(proj.page_count):
                c.update(w.lower() for w in re.findall(r'[A-Za-z]{3,}', proj.doc.page(i).get_text('text')))
            fixes = dominated_fixes(c)  # a misread the layer repeats ('drtery') is not a word
            self._mem[key + 'fix'] = fixes
            self._mem[key] = frozenset(w for w, n in c.items() if n >= 2 and w not in fixes)
        return self._mem[key]

    def _doc_fixes(self, proj) -> dict:
        self._doc_vocab(proj)
        return self._mem[self._cache_path(proj) + '#vocabfix']

    def _reread_hidden_labels(self, proj, page_idx: int, blocks: List[PdfTextBlock], warnings: List[str]) -> int:
        """A scan's own OCR layer reads small figure labels badly ("ctrcinnilex hutneritl" for
        "circumflex humeral", "humeral orrery"). Each label is read again with Windows OCR at
        three scales (small blurry labels read differently at each) and the reading whose words
        the other readings confirm most is kept; on a tie the layer's text stays
        (``best_reading``). Windows only, source languages Windows OCR can read, labels not
        already in the target language; lines stay lines (never joined). Returns the number
        replaced."""
        import platform
        from pdftranslator.modules.ocr.ocr_windows import no_ocr_pack, resolve_tag
        from pdftranslator.utils.config import pcfg
        from pdftranslator.utils.langcheck import already_in_language, nothing_to_translate
        from pdftranslator.utils.ocrfix import apply_word_map, best_reading, fix_suspicious_words
        import pymupdf as fitz
        tgt = pcfg.module.translate_target
        todo = [b for b in blocks if b.source == 'pdf_hidden' and b.role == 'figure_label' and not b.angle
                and not nothing_to_translate(' '.join(b.text)) and not already_in_language(' '.join(b.text), tgt)]
        fixes = self._doc_fixes(proj) if todo else {}
        for b in todo:  # misreads the layer repeats across the document (any platform)
            fixed = [apply_word_map(t, fixes) for t in b.text]
            if fixed != list(b.text):
                b.text = fixed
                for ln, t in zip(b.lines or [], fixed):
                    ln.text = t
        if not todo or platform.system() != 'Windows' or no_ocr_pack(resolve_tag('auto')) \
                or int(proj.doc.page(page_idx).rotation or 0) % 360:
            return 0
        key = '_reread_failed'
        if self.__dict__.get(key):
            return 0
        try:
            det = self._raster_detector('windows_ocr_text')
            if not det.all_model_loaded():
                det.load_model()
        except Exception as e:  # no winsdk / no language pack: keep the layer's text
            self.__dict__[key] = True
            warnings.append(f're-reading figure labels skipped: {e}')
            return 0
        n = 0
        for b in todo:
            x0, y0, x1, y1 = b.xyxy
            pad = 0.4 * max(1.0, b.font_size)
            clip = [x0 - pad, y0 - pad, x1 + pad, y1 + pad]
            reads, every = [], []  # whole-label readings (dpi, boxes, texts); all readings' texts
            for px_h in (20, 25, 30, 38, 50):  # text height in px
                dpi = min(800.0, max(150.0, 72.0 * px_h / max(3.0, b.font_size)))
                try:
                    img = proj.doc.render_page(page_idx, dpi, clip=fitz.Rect(clip))
                    boxes, texts = det.read_lines(np.ascontiguousarray(img[..., :3]), max_scale=1.0)
                except Exception as e:
                    warnings.append(f're-reading a figure label failed: {e}')
                    break
                every.append(texts)
                letters = sum(c.isalpha() for t in texts for c in t)
                # a whole reading has every line and most letters: a partial one ("Medial" /
                # "flex femoral" for "Medial circum- / flex femoral / artery") loses words
                if texts and len(texts) >= len(b.text) and \
                        letters >= 0.8 * sum(c.isalpha() for t in b.text for c in t):
                    reads.append((dpi, boxes, texts))
            known = self._doc_vocab(proj)
            best = best_reading([list(b.text)] + [r[2] for r in reads], known) if reads else 0
            if best == 0:
                # no whole clean reading: repair the layer's suspicious words one by one
                fixed = fix_suspicious_words(list(b.text), every, known)
                if fixed != list(b.text):
                    b.text = fixed
                    for ln, t in zip(b.lines or [], fixed):
                        ln.text = t
                    n += 1
                continue
            dpi, boxes, texts = reads[best - 1]
            k = 72.0 / dpi
            order = sorted(range(len(texts)), key=lambda i: (boxes[i][1], boxes[i][0]))
            texts = list(texts)
            for i, j in zip(order, order[1:]):  # 'Thoraco•' / 'acromial': a hyphen read as a dot
                if texts[i][-1:] in '.•·,' and texts[j][:1].islower():
                    texts[i] = texts[i][:-1] + '-'
            b.text = [texts[i] for i in order]
            b.lines = [LineInfo(bbox=[clip[0] + boxes[i][0] * k, clip[1] + boxes[i][1] * k,
                                      clip[0] + boxes[i][2] * k, clip[1] + boxes[i][3] * k],
                                baseline=clip[1] + boxes[i][3] * k - 0.2 * (boxes[i][3] - boxes[i][1]) * k,
                                text=texts[i]) for i in order]
            n += 1
        return n

    def _detect_vector_regions(self, det, proj, page_idx: int, regions) -> List[PdfTextBlock]:
        """MinerU image regions not backed by an embedded image (vector art, charts): run the
        raster detector on a page-raster crop. Boxes get no ``image_ref`` (nothing to inpaint)."""
        from pdftranslator.pdf import geometry
        import pymupdf as fitz
        page = proj.page(page_idx)
        out: List[PdfTextBlock] = []
        dpi = max(150, page.raster_dpi)
        rot = int(proj.doc.page(page_idx).rotation or 0)
        W, H = page.size_pt
        for r in regions:
            area = max(1e-6, (r[2] - r[0]) * (r[3] - r[1]))
            if sum(intersection_area(r, im['bbox']) for im in page.images) / area >= 0.5 or area < 400:
                continue
            # detect on the region as displayed, then frame px -> frame pt -> page pt
            img = np.ascontiguousarray(rot_px(proj.doc.render_page(page_idx, dpi, clip=fitz.Rect(r)), rot))
            f = to_frame(r, W, H, rot)
            _mask, blks = det.detect(img, proj)
            for b in blks:
                self._px_block_to_pt(b, lambda q, f=f: from_frame(
                    [v + o for v, o in zip(geometry.raster_px_to_pt(dpi, q), (f[0], f[1], f[0], f[1]))], W, H, rot))
                b.source = 'image'
                if rot:
                    b.angle = rot
                    self._frame_metrics(b)
            out.extend(blks)
        return out

    @staticmethod
    def _auto_raster_key(blocks: List[PdfTextBlock], full_page_raster: bool = False) -> str:
        """'auto': pages with a real text layer (born-digital) carry figures whose small labels
        Windows OCR reads whole; scanned pages (hidden OCR layer / no text) and hardsub get ctd.

        >>> from pdftranslator.utils.textblock import PdfTextBlock as B
        >>> k = MinerUDetector._auto_raster_key
        >>> k([B(xyxy=[0, 0, 1, 1], source='pdf_text')]), k([B(xyxy=[0, 0, 1, 1], source='pdf_hidden')]), k([])
        ('windows_ocr_text', 'ctd', 'ctd')
        """
        import platform
        from pdftranslator.modules.ocr.ocr_windows import no_ocr_pack, resolve_tag
        # Vietnamese source: Windows OCR has no recognizer, go straight to ctd (no warning per page)
        if platform.system() == 'Windows' and not full_page_raster and not no_ocr_pack(resolve_tag('auto')) and \
                any(b.source == 'pdf_text' for b in blocks):
            return 'windows_ocr_text'
        return 'ctd'

    def _raster_detector(self, key: str):
        cache = self.__dict__.setdefault('_rasters', {})
        if key not in cache:
            from pdftranslator.modules import build_module
            from pdftranslator.utils.config import pcfg
            cache[key] = build_module('textdetector', key, pcfg.module.get_params('textdetector').get(key) or {})
        self._raster = cache[key]
        return self._raster

    def _scan_block(self, tb, page_idx: int, page_images: List[Dict], dls: float, proj=None) -> PdfTextBlock:
        lines = [l for l in tb.lines if l.text.strip()] or []
        xfs = []   # font sizes from the x-height of raster lines
        cx, cy = (tb.bbox[0] + tb.bbox[2]) / 2, (tb.bbox[1] + tb.bbox[3]) / 2
        im = next((im for im in page_images
                   if im['bbox'][0] <= cx <= im['bbox'][2] and im['bbox'][1] <= cy <= im['bbox'][3]), None)
        # MinerU reads the page as displayed, so text upright there has angle = /Rotate. Text
        # in an embedded image usually runs along the image's x axis instead (a scan stored
        # upright in unrotated space shows sideways on a /Rotate page): try both, keep the
        # orientation whose raster splits into line-shaped rows.
        angle = int(proj.doc.page(page_idx).rotation or 0) if proj is not None else 0
        cands = [angle]
        if im is not None and im.get('transform'):
            ia = angle_from_vector(im['transform'][0], im['transform'][1])
            if ia != angle:
                cands.insert(0, ia)
        if not lines and proj is not None:
            # MinerU >= 4 gives one text per block and no line boxes: find the lines in the
            # raster ourselves and spread MinerU's words over them (lines are never joined;
            # 'force OCR' re-reads each line with the OCR module).
            W, H = proj.page(page_idx).size_pt
            crop = proj.doc.render_page(page_idx, _SPLIT_DPI, clip=_rect(tb.bbox))
            best = None
            for a in cands:
                fbox = to_frame(tb.bbox, W, H, a)
                fl = split_text_lines(np.ascontiguousarray(rot_px(crop, a)), fbox, _SPLIT_DPI)
                score = line_shape_score(fl)
                if best is None or score > best[0]:
                    best = (score, a, [from_frame(r, W, H, a) for r in fl])
            _, angle, boxes = best
            if boxes and angle == 0:
                xfs = [v for v in (xheight_font_size(np.ascontiguousarray(crop[..., :3]), tb.bbox, r, _SPLIT_DPI)
                                   for r in boxes) if v]
            if boxes:
                shown = int(proj.doc.page(page_idx).rotation or 0)
                # several lines: OCR reads each; text sideways on screen: MinerU read it sideways
                if (len(boxes) > 1 or angle != shown) and _ocr_will_run():
                    parts = [''] * len(boxes)   # the OCR step reads each line
                else:
                    lens = [(r[2] - r[0]) if angle in (0, 180) else (r[3] - r[1]) for r in boxes]
                    parts = distribute_words(tb.text, lens)
                from .mineru.layout import MinerULine
                lines = [MinerULine(r, t) for r, t in zip(boxes, parts)]
        infos = [LineInfo(bbox=list(l.bbox), baseline=l.bbox[3] - 0.22 * (l.bbox[3] - l.bbox[1]), text=l.text)
                 for l in lines]
        xyxy = list(tb.bbox)
        for l in infos:   # raster lines may reach slightly past MinerU's box
            xyxy = [min(xyxy[0], l.bbox[0]), min(xyxy[1], l.bbox[1]), max(xyxy[2], l.bbox[2]), max(xyxy[3], l.bbox[3])]
        b = PdfTextBlock(xyxy=xyxy, source='image', det_model=self.name, lines=infos,
                         text=[l.text for l in lines] if lines else [tb.text], line_spacing=dls)
        if infos:
            hs = sorted(l.bbox[3] - l.bbox[1] for l in infos)
            b.font_size = max(4.0, round(hs[len(hs) // 2] / 0.78, 2))
            if xfs:   # brackets / descenders make ink taller than the letters
                b.font_size = max(4.0, round(min(b.font_size, sorted(xfs)[len(xfs) // 2]), 2))
            if len(infos) >= 2:
                d = sorted(infos[k + 1].baseline - infos[k].baseline for k in range(len(infos) - 1))
                b.line_spacing = round(max(0.8, d[len(d) // 2] / b.font_size), 3)
            if tb.is_title or len(infos) == 1:
                b.align = 'left'
        if angle:
            b.angle = angle
            self._frame_metrics(b)
            b.line_spacing = round(max(0.8, b.line_spacing), 3) if len(infos) >= 2 else dls
        if im is not None:
            b.image_ref = {'page': page_idx, 'xref': im['xref'], 'occurrence': im.get('occurrence', 0)}
        return b

    def test_connection(self) -> Dict:
        if self._client is None:
            self._load_model()
        return self._client.health()
