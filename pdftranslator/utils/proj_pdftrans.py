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

    def to_dict(self) -> Dict:
        return {'size_pt': self.size_pt, 'rotation': self.rotation, 'raster_dpi': self.raster_dpi,
                'images': self.images, 'finish_code': int(self.finish_code),
                'blocks': [b.to_dict() for b in self.blocks]}

    @classmethod
    def from_dict(cls, d: Dict) -> 'PageData':
        p = cls()
        p.size_pt = list(d.get('size_pt', [0, 0]))
        p.rotation = int(d.get('rotation', 0))
        p.raster_dpi = int(d.get('raster_dpi', 144))
        p.images = list(d.get('images', []))
        p.finish_code = int(d.get('finish_code', 0))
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


def project_paths(pdf_path: str) -> Dict[str, str]:
    stem, _ = osp.splitext(pdf_path)
    work = stem + '.pdftrans'
    return {'json': stem + '.pdftrans.json', 'work': work, 'images': osp.join(work, 'images'),
            'masks': osp.join(work, 'masks'), 'cache': osp.join(work, 'cache'), 'backup': osp.join(work, 'backup')}


class ProjPdfTrans:
    def __init__(self):
        self.pdf_path: str = ''
        self.pdf_sha256: str = ''
        self.page_count: int = 0
        self.current_page: int = 0
        self.pages: Dict[str, PageData] = {}
        self.settings_snapshot: Dict = {}
        self.doc = None  # PdfDocument
        self.lock = threading.RLock()
        self.sha_mismatch = False

    # ---- paths ----------------------------------------------------------
    @property
    def paths(self) -> Dict[str, str]:
        return project_paths(self.pdf_path)

    def is_empty(self) -> bool:
        return not self.pdf_path

    def page(self, idx: int) -> PageData:
        return self.pages[str(idx)]

    def page_keys(self) -> List[int]:
        return list(range(self.page_count))

    # ---- open / save ----------------------------------------------------
    def load(self, pdf_path: str, dpi: int = 144) -> 'ProjPdfTrans':
        from pdftranslator.pdf.document import PdfDocument, file_sha256
        pdf_path = osp.abspath(pdf_path)
        self.pdf_path = pdf_path
        self.doc = PdfDocument(pdf_path)
        self.page_count = self.doc.page_count
        self.pdf_sha256 = file_sha256(pdf_path)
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
            w, h = self.doc.page_size(i)
            p.size_pt = [w, h]
            p.rotation = self.doc.page_rotation(i)
            if not p.images:
                p.images = [im.to_dict() for im in self.doc.images(i)]
                p.raster_dpi = dpi
        for k in [k for k in self.pages if not k.isdigit() or int(k) >= self.page_count]:
            LOGGER.warning(f'Project page {k} not in PDF, dropped.')
            self.pages.pop(k)
        return self

    def _from_dict(self, data: Dict) -> None:
        pdf = data.get('pdf', {})
        saved_sha = pdf.get('sha256', '')
        self.sha_mismatch = bool(saved_sha) and saved_sha != self.pdf_sha256
        if self.sha_mismatch:
            LOGGER.warning('PDF content changed since the project was saved (sha256 mismatch).')
        self.current_page = int(data.get('current_page', 0))
        self.settings_snapshot = dict(data.get('settings_snapshot', {}))
        for k, v in data.get('pages', {}).items():
            self.pages[str(k)] = PageData.from_dict(v)

    def to_dict(self) -> Dict:
        return {
            'version': PROJECT_VERSION,
            'pdf': {'path': osp.basename(self.pdf_path), 'sha256': self.pdf_sha256, 'page_count': self.page_count},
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
