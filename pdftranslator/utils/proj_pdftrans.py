"""PDF translation project (replaces BallonsTranslator ``ProjImgTrans``).

Files (spec 3.2):
- ``<name>.pdftrans.json`` next to the PDF
- ``<name>.pdftrans/`` working dir: ``images/`` (inpainted embedded images), ``masks/``,
  ``cache/``, ``backup/``
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import os.path as osp
import shutil
import threading
from enum import IntFlag
from typing import Dict, List, Optional

import cv2
import numpy as np

from .logger import logger as LOGGER
from .textblock import PdfTextBlock

PROJECT_VERSION = 1


class RunStatus(IntFlag):
    EMPTY = 0
    FIN_DET = 1
    FIN_OCR = 2
    FIN_INPAINT = 4
    FIN_TRANSLATE = 8
    FIN_FIT = 16


class PageData:
    def __init__(self):
        self.size_pt: List[float] = [0.0, 0.0]
        self.rotation: int = 0
        self.raster_dpi: int = 144
        self.images: List[Dict] = []  # ImageInfo.to_dict() + optional 'inpainted', 'moved_to'
        self.finish_code: int = 0
        self.blocks: List[PdfTextBlock] = []
        # page removed from the translation (page list > Remove page): skipped by the pipeline and
        # left out of the output PDF; the source PDF is never changed and the page can come back
        self.removed: bool = False

    def to_dict(self) -> Dict:
        return {'size_pt': self.size_pt, 'rotation': self.rotation, 'raster_dpi': self.raster_dpi,
                'images': self.images, 'finish_code': int(self.finish_code),
                'blocks': [b.to_dict() for b in self.blocks], **({'removed': True} if self.removed else {})}

    @classmethod
    def from_dict(cls, d: Dict) -> 'PageData':
        p = cls()
        p.size_pt = list(d.get('size_pt', [0, 0]))
        p.rotation = int(d.get('rotation', 0))
        p.raster_dpi = int(d.get('raster_dpi', 144))
        p.images = list(d.get('images', []))
        p.finish_code = int(d.get('finish_code', 0))
        p.removed = bool(d.get('removed', False))
        for bd in d.get('blocks', []):
            try:
                p.blocks.append(PdfTextBlock.from_dict(bd))
            except Exception as e:
                LOGGER.warning(f'Dropped malformed text block: {e}')
        return p

    def image_entry(self, xref: int, occurrence: int = 0) -> Optional[Dict]:
        for im in self.images:
            if im.get('xref') == xref and im.get('occurrence', 0) == occurrence:
                return im
        return None

    def block_by_id(self, bid: str) -> Optional[PdfTextBlock]:
        for b in self.blocks:
            if b.id == bid:
                return b
        return None


def project_paths(pdf_path: str, cache_dir: Optional[str] = None) -> Dict[str, str]:
    """``json`` and ``backup`` stay next to the PDF (project data); working images and other
    caches live in the PDF's cache folder (pdf/cache.py) when there is one."""
    stem, _ = osp.splitext(pdf_path)
    old_work = stem + '.pdftrans'
    work = cache_dir or old_work
    return {'json': stem + '.pdftrans.json', 'work': work, 'images': osp.join(work, 'images'),
            'masks': osp.join(work, 'masks'), 'cache': osp.join(work, 'cache'),
            'backup': osp.join(old_work, 'backup'), 'old_work': old_work}


def image_dpi(im: Dict) -> float:
    """Resolution of one placed image (px per inch along its larger side).

    >>> image_dpi({'px_size': [1000, 500], 'bbox': [0, 0, 360, 180]})
    200.0
    """
    w_px, h_px = im.get('px_size') or (0, 0)
    x0, y0, x1, y1 = im.get('bbox') or (0, 0, 0, 0)
    w_pt, h_pt = abs(x1 - x0), abs(y1 - y0)
    if w_px >= h_px and w_pt > 1:
        return w_px / (w_pt / 72.0)
    if h_pt > 1:
        return h_px / (h_pt / 72.0)
    return 0.0


def native_dpi(doc, sample: int = 60, lo: int = 72, hi: int = 600, default: int = 144) -> int:
    """One raster DPI for the whole document: the median resolution of its images that cover
    at least a tenth of the page (scans, figures), from up to ``sample`` evenly spread pages;
    ``default`` for a PDF without such images."""
    n = doc.page_count
    idx = sorted({int(k * n / sample) for k in range(sample)}) if n > sample else range(n)
    vals = []
    for i in idx:
        try:
            pw, ph = doc.page_size(i)
            for im in doc.images(i):
                d = im.to_dict() if hasattr(im, 'to_dict') else im
                x0, y0, x1, y1 = d['bbox']
                if abs(x1 - x0) * abs(y1 - y0) >= 0.1 * pw * ph:
                    v = image_dpi(d)
                    if v > 0:
                        vals.append(v)
        except Exception:
            continue
    if not vals:
        return default
    vals.sort()
    return int(max(lo, min(hi, round(vals[len(vals) // 2]))))


class ProjPdfTrans:
    def __init__(self):
        self.pdf_path: str = ''
        self.pdf_sha256: str = ''
        self.page_count: int = 0
        self.current_page: int = 0
        self.pages: Dict[str, PageData] = {}
        self.settings_snapshot: Dict = {}
        self.doc = None  # PdfDocument
        self.cache = None  # pdf.cache.PdfCache
        self.lock = threading.RLock()
        self.sha_mismatch = False
        self.pdf_fingerprint: str = ''   # '<size>:<md5 of the first 100 KB>'

    # ---- paths ----------------------------------------------------------
    @property
    def paths(self) -> Dict[str, str]:
        return project_paths(self.pdf_path, self.cache.dir if self.cache is not None else None)

    def text_dict(self, page_idx: int) -> Optional[Dict]:
        """Text layer of a page (``get_text('dict')``) from the cache, None without one."""
        if self.cache is None:
            return None
        o = self.cache.objects(page_idx, self.doc.handle() if self.doc is not None else None)
        return o.get('text') if o else None

    def is_empty(self) -> bool:
        return not self.pdf_path

    def page(self, idx: int) -> PageData:
        return self.pages[str(idx)]

    def page_keys(self) -> List[int]:
        """Pages to translate: every page that was not removed."""
        return [i for i in range(self.page_count) if not self.is_removed(i)]

    def is_removed(self, idx: int) -> bool:
        p = self.pages.get(str(idx))
        return bool(p is not None and p.removed)

    def removed_pages(self) -> List[int]:
        return [i for i in range(self.page_count) if self.is_removed(i)]

    def set_removed(self, idx: int, removed: bool = True) -> None:
        self.page(idx).removed = bool(removed)

    # ---- open / save ----------------------------------------------------
    def load(self, pdf_path: str, dpi: int = 144, use_cache: bool = True,
             cache_root: Optional[str] = None) -> 'ProjPdfTrans':
        from pdftranslator.pdf.document import PdfDocument
        pdf_path = osp.abspath(pdf_path)
        self.pdf_path = pdf_path
        self.doc = PdfDocument(pdf_path)
        self.page_count = self.doc.page_count
        if not dpi:   # Settings > General > Raster DPI 0: the resolution of the document's images
            dpi = native_dpi(self.doc)
            LOGGER.info(f'Raster DPI: native {dpi}')
        self.cache = None
        if use_cache:
            from pdftranslator.pdf.cache import PdfCache
            try:
                self.cache = PdfCache(pdf_path, cache_root, dpi).open(self.doc.handle())
            except Exception as e:
                LOGGER.warning(f'PDF cache unavailable ({e}); working without it.')
                self.cache = None
        if self.cache is not None:
            self.pdf_fingerprint = f"{self.cache.info['size']}:{self.cache.info['md5_head']}"
        else:
            from pdftranslator.pdf.cache import head_md5
            self.pdf_fingerprint = f'{os.path.getsize(pdf_path)}:{head_md5(pdf_path)}'
        self.pdf_sha256 = ''
        self.pages = {}
        jp = self.paths['json']
        if osp.exists(jp):
            try:
                with open(jp, 'r', encoding='utf8') as f:
                    data = json.load(f)
                self._from_dict(data)
            except Exception as e:
                LOGGER.warning(f'Failed to read project {jp}: {e}; starting fresh (file left untouched).')
                self.pages = {}
        for i in range(self.page_count):
            key = str(i)
            if key not in self.pages:
                self.pages[key] = PageData()
            p = self.pages[key]
            obj = self.cache.meta(i) if self.cache is not None else None
            if obj:
                p.size_pt, p.rotation = list(obj['size_pt']), int(obj['rotation'])
            else:
                w, h = self.doc.page_size(i)
                p.size_pt = [w, h]
                p.rotation = self.doc.page_rotation(i)
            if not p.images:
                p.images = [dict(im) for im in obj['images']] if obj else [im.to_dict() for im in self.doc.images(i)]
                p.raster_dpi = dpi
        for k in [k for k in self.pages if not k.isdigit() or int(k) >= self.page_count]:
            LOGGER.warning(f'Project page {k} not in PDF, dropped.')
            self.pages.pop(k)
        self._check_working_images()
        return self

    def _check_working_images(self) -> None:
        """Inpainted copies live in the cache: move those of an older project layout
        (``<name>.pdftrans/images``) there; a copy that is gone (cache cleared, page changed)
        is forgotten and the page's inpaint step marked as not done."""
        work, old = self.paths['work'], self.paths['old_work']
        for k, p in self.pages.items():
            for im in p.images:
                rel = im.get('inpainted')
                if not rel:
                    continue
                dst = osp.join(work, rel)
                if osp.exists(dst):
                    continue
                src = osp.join(old, rel)
                if osp.normcase(src) != osp.normcase(dst) and osp.exists(src):
                    try:
                        os.makedirs(osp.dirname(dst), exist_ok=True)
                        shutil.move(src, dst)
                        msrc = osp.join(old, 'masks', osp.basename(rel))
                        if osp.exists(msrc):
                            os.makedirs(self.paths['masks'], exist_ok=True)
                            shutil.move(msrc, osp.join(self.paths['masks'], osp.basename(rel)))
                        continue
                    except OSError as e:
                        LOGGER.warning(f'Cannot move {src} to the cache: {e}')
                        continue
                im.pop('inpainted', None)
                p.finish_code &= ~int(RunStatus.FIN_INPAINT)

    def _from_dict(self, data: Dict) -> None:
        pdf = data.get('pdf', {})
        saved_fp = pdf.get('fingerprint', '')
        if saved_fp:
            self.sha_mismatch = saved_fp != self.pdf_fingerprint
        elif pdf.get('sha256'):   # project saved by 0.1.0: compare once by sha256
            from pdftranslator.pdf.document import file_sha256
            self.pdf_sha256 = file_sha256(self.pdf_path)
            self.sha_mismatch = pdf['sha256'] != self.pdf_sha256
        else:
            self.sha_mismatch = False
        if self.sha_mismatch:
            LOGGER.warning('PDF content changed since the project was saved.')
        self.current_page = int(data.get('current_page', 0))
        self.settings_snapshot = dict(data.get('settings_snapshot', {}))
        for k, v in data.get('pages', {}).items():
            self.pages[str(k)] = PageData.from_dict(v)

    def to_dict(self) -> Dict:
        return {
            'version': PROJECT_VERSION,
            'pdf': {'path': osp.basename(self.pdf_path), 'fingerprint': self.pdf_fingerprint,
                    'page_count': self.page_count},
            'current_page': self.current_page,
            'pages': {k: self.pages[k].to_dict() for k in sorted(self.pages, key=int)},
            'settings_snapshot': self.settings_snapshot,
        }

    def save(self, backup: bool = False, backup_keep: int = 10) -> None:
        with self.lock:
            jp = self.paths['json']
            if backup and osp.exists(jp):
                self.backup(backup_keep)
            tmp = jp + '.tmp'
            with open(tmp, 'w', encoding='utf8') as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)
            os.replace(tmp, jp)

    def backup(self, keep: int = 10) -> Optional[str]:
        jp = self.paths['json']
        if not osp.exists(jp):
            return None
        bdir = self.paths['backup']
        os.makedirs(bdir, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        dst = osp.join(bdir, f'{stamp}.pdftrans.json')
        shutil.copy2(jp, dst)
        olds = sorted(glob.glob(osp.join(bdir, '*.pdftrans.json')))
        for old in olds[:-keep] if keep > 0 else []:
            try:
                os.remove(old)
            except OSError:
                pass
        return dst

    def list_backups(self) -> List[str]:
        return sorted(glob.glob(osp.join(self.paths['backup'], '*.pdftrans.json')), reverse=True)

    def restore_backup(self, path: str) -> None:
        with self.lock, open(path, 'r', encoding='utf8') as f:
            data = json.load(f)
        self.pages = {}
        self._from_dict(data)

    # ---- working images ---------------------------------------------------
    def inpainted_path(self, page_idx: int, xref: int, occurrence: int = 0) -> str:
        return osp.join(self.paths['images'], f'p{page_idx}_x{xref}_o{occurrence}.png')

    def mask_path(self, page_idx: int, xref: int, occurrence: int = 0) -> str:
        return osp.join(self.paths['masks'], f'p{page_idx}_x{xref}_o{occurrence}.png')

    def save_image(self, path: str, img: np.ndarray) -> None:
        os.makedirs(osp.dirname(path), exist_ok=True)
        if img.ndim == 3 and img.shape[2] == 4:
            out = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
        elif img.ndim == 3:
            out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            out = img
        ok, buf = cv2.imencode('.png', out)
        if not ok:
            raise IOError(f'cannot encode {path}')
        buf.tofile(path)  # unicode-safe on Windows

    @staticmethod
    def load_image(path: str, keep_alpha: bool = True) -> Optional[np.ndarray]:
        if not osp.exists(path):
            return None
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            return img
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA) if keep_alpha else cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def save_inpainted(self, page_idx: int, xref: int, occurrence: int, img: np.ndarray) -> str:
        path = self.inpainted_path(page_idx, xref, occurrence)
        self.save_image(path, img)
        entry = self.page(page_idx).image_entry(xref, occurrence)
        if entry is not None:
            entry['inpainted'] = osp.relpath(path, self.paths['work']).replace('\\', '/')
        return path

    def load_inpainted(self, page_idx: int, xref: int, occurrence: int = 0) -> Optional[np.ndarray]:
        return self.load_image(self.inpainted_path(page_idx, xref, occurrence))

    def save_mask(self, page_idx: int, xref: int, occurrence: int, mask: np.ndarray) -> None:
        self.save_image(self.mask_path(page_idx, xref, occurrence), mask)

    def load_mask(self, page_idx: int, xref: int, occurrence: int = 0) -> Optional[np.ndarray]:
        m = self.load_image(self.mask_path(page_idx, xref, occurrence))
        if m is not None and m.ndim == 3:
            m = m[..., 0]
        return m

    # ---- progress -----------------------------------------------------------
    def update_page_progress(self, page_idx: int, status: RunStatus) -> None:
        with self.lock:
            self.page(page_idx).finish_code |= int(status)

    def reset_page_progress(self, page_idx: int, status: RunStatus) -> None:
        with self.lock:
            self.page(page_idx).finish_code &= ~int(status)

    def output_pdf_path(self, suffix: str = '.vi.pdf') -> str:
        stem, _ = osp.splitext(self.pdf_path)
        return stem + suffix
