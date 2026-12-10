"""Per-PDF cache: page rasters (JPG), thumbnails, the original objects of each page (text
layer, image placements, links) as JSON, and the working images (masks, inpainted copies).

Layout of ``<cache root>/<pdf name, shortened>_<hash of its path>/``::

    info.json          file name, path, size, created / modified time, md5 of the first
                       100 KB, page count, raster dpi, per-page fingerprints
    pages/p0001.jpg    page raster at the project dpi (display)
    thumbs/p0001.jpg   page-list thumbnail
    objects/p0001.json text layer (``get_text('dict')``), image placements, links
    images/  masks/    inpainted copies / text masks of embedded images (pipeline)

The cache only makes things fast, it never replaces the PDF: on every open the size and
modification time are compared with ``info.json``; when they differ, the md5 of the first
100 KB and a fingerprint of every page (content stream, size, rotation, images) find the
pages that changed, and only those are extracted again. Extraction runs in a pool of
processes (PyMuPDF holds the GIL while rendering, threads would use one core).
"""
from __future__ import annotations

import concurrent.futures as cf
from concurrent.futures.process import BrokenProcessPool
import hashlib
import json
import os
import os.path as osp
import re
import shutil
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

from pdftranslator.utils.logger import logger as LOGGER

CACHE_VERSION = 1
META_KEYS = ('size_pt', 'rotation', 'images', 'links')   # small: kept in info.json
HEAD_BYTES = 100 * 1024
THUMB_SIDE = 160
JPG_QUALITY = 90


def default_root() -> str:
    from pdftranslator.utils import shared
    try:
        from pdftranslator.utils.config import pcfg
        if getattr(pcfg, 'cache', None) is not None and pcfg.cache.dir:
            return pcfg.cache.dir
    except Exception:
        pass
    return shared.cache_dir


def head_md5(path: str, n: int = HEAD_BYTES) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read(n)).hexdigest()


def cache_name(pdf_path: str) -> str:
    """Folder name: the PDF name cut to 40 chars (safe characters) + 8 hex of its full path.

    >>> cache_name(r'C:\\books\\Chẩn đoán hình ảnh: tập 1.pdf')[:-9]
    'Chẩn đoán hình ảnh_ tập 1'
    """
    stem = osp.splitext(osp.basename(pdf_path))[0]
    safe = re.sub(r'[\\/:*?"<>|\x00-\x1f]', '_', stem).strip(' .')[:40].rstrip(' .') or 'pdf'
    h = hashlib.md5(osp.normcase(osp.abspath(pdf_path)).encode('utf8')).hexdigest()[:8]
    return f'{safe}_{h}'


def _text_flags():
    import pymupdf as fitz
    return fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_MEDIABOX_CLIP


def page_fingerprint(page) -> str:
    """md5 of what makes a page look the way it does."""
    h = hashlib.md5()
    try:
        h.update(page.read_contents() or b'')
    except Exception:
        pass
    h.update(repr((tuple(page.rect), page.rotation)).encode())
    try:
        for info in page.get_image_info():
            h.update(repr((info.get('width'), info.get('height'), info.get('bpc'),
                           [round(v, 2) for v in info.get('bbox', ())])).encode())
        h.update(repr(sorted(int(x[0]) for x in page.get_images(full=True))).encode())
    except Exception:
        pass
    return h.hexdigest()


def _jsonable(o):
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, bytes):
        return None
    if hasattr(o, '__iter__') and not isinstance(o, str):   # fitz.Rect / Point / Quad
        try:
            return [float(x) for x in o]
        except Exception:
            return str(o)
    return o


def page_objects(doc, i: int) -> Dict:
    """Original objects of page ``i`` (unrotated page space, as the rest of the app)."""
    from pdftranslator.pdf.document import unrotated_rect
    page = doc[i]
    r = unrotated_rect(page)
    seen: Dict[int, int] = {}
    images = []
    from pdftranslator.pdf.document import image_infos
    for info in image_infos(page):
        xref = int(info.get('xref') or 0)
        if xref <= 0:
            continue
        bbox = [float(v) for v in info['bbox']]
        if bbox[2] - bbox[0] < 1 or bbox[3] - bbox[1] < 1:
            continue
        images.append({'xref': xref, 'bbox': [round(v, 2) for v in bbox],
                       'transform': [round(float(v), 4) for v in info['transform']],
                       'px_size': [int(info['width']), int(info['height'])], 'occurrence': seen.get(xref, 0)})
        seen[xref] = seen.get(xref, 0) + 1
    links = []
    for ln in page.get_links():
        d = {k: ln.get(k) for k in ('kind', 'uri', 'page', 'file', 'name') if ln.get(k) not in (None, '')}
        if ln.get('from') is not None:
            d['from'] = [round(float(v), 2) for v in ln['from']]
        links.append(d)
    text = page.get_text('dict', flags=_text_flags())
    return {'size_pt': [float(r.width), float(r.height)], 'rotation': int(page.rotation), 'images': images,
            'links': links, 'text': _jsonable(text)}


def _extract_worker(pdf_path: str, pages: Sequence[int], dpi: int, out_dir: str, thumb_side: int,
                    quality: int) -> Dict[int, Dict]:
    """Runs in a child process: rasters, thumbnails and objects of ``pages``."""
    import pymupdf as fitz
    from pdftranslator.pdf.document import unrotated_pixmap
    done: Dict[int, Dict] = {}
    doc = fitz.open(pdf_path)
    try:
        for i in pages:
            page = doc[i]
            fp = page_fingerprint(page)
            pix = unrotated_pixmap(page, dpi)
            _atomic_write(osp.join(out_dir, 'pages', f'p{i + 1:04d}.jpg'), pix.tobytes('jpg', jpg_quality=quality))
            z = thumb_side / max(page.rect.width, page.rect.height)
            tp = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)   # thumbnails as displayed
            _atomic_write(osp.join(out_dir, 'thumbs', f'p{i + 1:04d}.jpg'), tp.tobytes('jpg', jpg_quality=85))
            obj = page_objects(doc, i)
            _atomic_write(osp.join(out_dir, 'objects', f'p{i + 1:04d}.json'),
                          json.dumps(obj, ensure_ascii=False).encode('utf8'))
            done[i] = {'fp': fp, 'meta': {k: obj[k] for k in META_KEYS}}
    finally:
        doc.close()
    return done


def _atomic_write(path: str, data: bytes) -> None:
    os.makedirs(osp.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


class PdfCache:
    def __init__(self, pdf_path: str, root: Optional[str] = None, dpi: int = 144):
        self.pdf_path = osp.abspath(pdf_path)
        self.root = osp.abspath(root or default_root())
        self.dir = osp.join(self.root, cache_name(self.pdf_path))
        self.dpi = int(dpi)
        self.lock = threading.RLock()
        self.info: Dict = {}
        self._objects: Dict[int, Dict] = {}
        self.stale: List[int] = []    # pages whose raster / objects must be (re)extracted

    # ---- paths ------------------------------------------------------------------
    def page_jpg(self, i: int) -> str:
        return osp.join(self.dir, 'pages', f'p{i + 1:04d}.jpg')

    def thumb_jpg(self, i: int) -> str:
        return osp.join(self.dir, 'thumbs', f'p{i + 1:04d}.jpg')

    def objects_json(self, i: int) -> str:
        return osp.join(self.dir, 'objects', f'p{i + 1:04d}.json')

    @property
    def images_dir(self) -> str:
        return osp.join(self.dir, 'images')

    @property
    def masks_dir(self) -> str:
        return osp.join(self.dir, 'masks')

    # ---- validation -----------------------------------------------------------------
    def _file_stat(self) -> Dict:
        st = os.stat(self.pdf_path)
        return {'size': int(st.st_size), 'mtime': round(st.st_mtime, 3), 'ctime': round(st.st_ctime, 3)}

    def open(self, doc=None) -> 'PdfCache':
        """Read / check ``info.json``; fills ``self.stale`` with the pages to extract.
        ``doc``: an open fitz.Document of the PDF (fingerprints are only computed when the
        file changed)."""
        import pymupdf as fitz
        os.makedirs(self.dir, exist_ok=True)
        st = self._file_stat()
        info = {}
        ip = osp.join(self.dir, 'info.json')
        if osp.exists(ip):
            try:
                with open(ip, 'r', encoding='utf8') as f:
                    info = json.load(f)
            except Exception:
                info = {}
        own = doc is None
        doc = doc or fitz.open(self.pdf_path)
        try:
            n = doc.page_count
            same_file = (info.get('version') == CACHE_VERSION and info.get('size') == st['size']
                         and abs(float(info.get('mtime', 0)) - st['mtime']) < 0.01
                         and info.get('page_count') == n)
            old_fp: List[str] = list(info.get('pages') or [])
            if same_file:
                fps = old_fp + [''] * (n - len(old_fp))
                md5 = info.get('md5_head') or head_md5(self.pdf_path)
            else:
                md5 = head_md5(self.pdf_path)
                # nothing cached yet: every page is extracted anyway (fingerprints come back
                # from the workers); else find the pages that changed
                fps = [page_fingerprint(doc[i]) for i in range(n)] if old_fp else [''] * n
            dpi_changed = int(info.get('dpi', self.dpi)) != self.dpi
            stale = []
            for i in range(n):
                have = osp.exists(self.page_jpg(i)) and osp.exists(self.objects_json(i)) and osp.exists(self.thumb_jpg(i))
                if not have or dpi_changed or (i >= len(old_fp)) or old_fp[i] != fps[i] or not fps[i]:
                    stale.append(i)
            changed = [i for i in range(min(n, len(old_fp))) if old_fp[i] and old_fp[i] != fps[i]]
            old_meta = list(info.get('meta') or [])
            stale_set = set(stale)
            if not same_file and changed:
                # the working images of a changed page no longer match it
                for d in (self.images_dir, self.masks_dir):
                    for i in changed:
                        for f in _glob_page(d, i):
                            try:
                                os.remove(f)
                            except OSError:
                                pass
            self.info = {'version': CACHE_VERSION, 'file': osp.basename(self.pdf_path), 'path': self.pdf_path,
                         'size': st['size'], 'ctime': st['ctime'], 'mtime': st['mtime'], 'md5_head': md5,
                         'page_count': n, 'dpi': self.dpi, 'pages': fps, 'changed_pages': changed,
                         'meta': [old_meta[i] if i < len(old_meta) and i not in stale_set else None
                                  for i in range(n)],
                         'checked': time.strftime('%Y-%m-%d %H:%M:%S')}
            self.stale = stale
            self._save_info()
        finally:
            if own:
                doc.close()
        return self

    def _save_info(self) -> None:
        with self.lock:
            _atomic_write(osp.join(self.dir, 'info.json'),
                          json.dumps(self.info, ensure_ascii=False, indent=1).encode('utf8'))

    @property
    def changed_pages(self) -> List[int]:
        return list(self.info.get('changed_pages') or [])

    # ---- objects ----------------------------------------------------------------------
    def objects(self, i: int, doc=None) -> Optional[Dict]:
        """Cached objects of page ``i``; computed (and stored) from ``doc`` when missing."""
        with self.lock:
            o = self._objects.get(i)
        if o is not None:
            return o
        p = self.objects_json(i)
        if i not in self.stale and osp.exists(p):
            try:
                with open(p, 'r', encoding='utf8') as f:
                    o = json.load(f)
            except Exception:
                o = None
        if o is None and doc is not None:
            o = page_objects(doc, i)
            try:
                _atomic_write(p, json.dumps(o, ensure_ascii=False).encode('utf8'))
            except OSError:
                pass
        if o is not None:
            with self.lock:
                if len(self._objects) > 64:
                    self._objects.pop(next(iter(self._objects)))
                self._objects[i] = o
        return o

    def meta(self, i: int) -> Optional[Dict]:
        """Size, rotation, image placements and links of page ``i`` (None until extracted)."""
        m = self.info.get('meta') or []
        return m[i] if i < len(m) and i not in self.stale else None

    def has_raster(self, i: int) -> bool:
        return i not in self.stale and osp.exists(self.page_jpg(i))

    # ---- extraction ---------------------------------------------------------------------
    def extract(self, pages: Optional[Sequence[int]] = None, on_page: Optional[Callable[[int], None]] = None,
                workers: int = 0, stop_event=None, first: Sequence[int] = ()) -> int:
        """Extract ``pages`` (default: the stale ones) with a process pool; ``on_page(i)`` is
        called as each page is ready. ``first``: pages to do before the others."""
        todo = list(self.stale if pages is None else pages)
        if not todo:
            return 0
        pri = [p for p in first if p in todo]
        todo = pri + [p for p in todo if p not in pri]
        workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
        chunk = 4 if len(todo) > workers * 4 else 1
        chunks = [todo[k:k + chunk] for k in range(0, len(todo), chunk)]
        done = 0

        def sequential(pages_left) -> int:
            n = 0
            for k in range(0, len(pages_left), chunk):
                if stop_event is not None and stop_event.is_set():
                    break
                n += self._finish(_extract_worker(self.pdf_path, pages_left[k:k + chunk], self.dpi, self.dir,
                                                  THUMB_SIDE, JPG_QUALITY), on_page)
            return n

        if workers == 1 or len(todo) <= 2:
            return sequential(todo)
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        try:
            with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futs = [ex.submit(_extract_worker, self.pdf_path, c, self.dpi, self.dir, THUMB_SIDE, JPG_QUALITY)
                        for c in chunks]
                for f in cf.as_completed(futs):
                    if stop_event is not None and stop_event.is_set():
                        for g in futs:
                            g.cancel()
                        break
                    done += self._finish(f.result(), on_page)
        except BrokenProcessPool as e:
            # a worker died (blocked by antivirus, out of memory...): finish in this process
            LOGGER.warning(f'PDF cache: process pool failed ({e}); extracting the rest here.')
            done += sequential([p for p in todo if p in self.stale])
        return done

    def _finish(self, res: Dict[int, Dict], on_page) -> int:
        with self.lock:
            fps = self.info.setdefault('pages', [])
            metas = self.info.setdefault('meta', [])
            for i, r in res.items():
                while len(fps) <= i:
                    fps.append('')
                while len(metas) <= i:
                    metas.append(None)
                fps[i], metas[i] = r['fp'], r['meta']
                if i in self.stale:
                    self.stale.remove(i)
                self._objects.pop(i, None)
            self._save_info()
        for i in sorted(res):
            if on_page:
                on_page(i)
        return len(res)

    # ---- housekeeping -------------------------------------------------------------------
    def size_bytes(self) -> int:
        return dir_size(self.dir)


def _glob_page(d: str, i: int) -> List[str]:
    if not osp.isdir(d):
        return []
    pre = f'p{i}_'
    return [osp.join(d, f) for f in os.listdir(d) if f.startswith(pre)]


def dir_size(d: str) -> int:
    total = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                total += osp.getsize(osp.join(root, f))
            except OSError:
                pass
    return total


def clear_cache(root: Optional[str] = None, keep: Sequence[str] = ()) -> int:
    """Delete every PDF cache under ``root`` except the folders in ``keep``; returns bytes
    freed. Only folders with an ``info.json`` are touched."""
    root = osp.abspath(root or default_root())
    freed = 0
    if not osp.isdir(root):
        return 0
    keep = {osp.normcase(osp.abspath(k)) for k in keep}
    for name in os.listdir(root):
        d = osp.join(root, name)
        if not osp.isdir(d) or osp.normcase(d) in keep or not osp.exists(osp.join(d, 'info.json')):
            continue
        freed += dir_size(d)
        shutil.rmtree(d, ignore_errors=True)
    return freed


def move_cache(old_root: str, new_root: str) -> int:
    """Move every PDF cache folder (those with an ``info.json``) from ``old_root`` to
    ``new_root`` when the cache folder setting changes, so inpainted images and masks are
    not lost. Folders already present in ``new_root`` are left as they are. Returns the
    number of folders moved.

    >>> import tempfile
    >>> a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
    >>> os.makedirs(osp.join(a, 'x_1')); _ = open(osp.join(a, 'x_1', 'info.json'), 'w').write('{}')
    >>> move_cache(a, b), osp.exists(osp.join(b, 'x_1', 'info.json')), osp.exists(osp.join(a, 'x_1'))
    (1, True, False)
    """
    import shutil
    old_root, new_root = osp.abspath(old_root), osp.abspath(new_root)
    if osp.normcase(old_root) == osp.normcase(new_root) or not osp.isdir(old_root):
        return 0
    os.makedirs(new_root, exist_ok=True)
    n = 0
    for name in os.listdir(old_root):
        src = osp.join(old_root, name)
        dst = osp.join(new_root, name)
        if not osp.isdir(src) or not osp.exists(osp.join(src, 'info.json')) or osp.exists(dst):
            continue
        try:
            shutil.move(src, dst)
            n += 1
        except OSError as e:
            LOGGER.warning(f'Cannot move cache {src} -> {dst}: {e}')
    return n
