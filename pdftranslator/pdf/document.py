"""PDF access layer. ``fitz.Document`` is not thread-safe, so every thread opens its own
handle through :meth:`PdfDocument.handle` (one handle per thread, cached)."""
from __future__ import annotations

import hashlib
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymupdf as fitz


@dataclass
class ImageInfo:
    xref: int
    bbox: List[float]
    transform: List[float]
    px_size: Tuple[int, int]
    occurrence: int = 0  # n-th placement of this xref on the page

    def to_dict(self) -> Dict:
        return {'xref': self.xref, 'bbox': [round(v, 2) for v in self.bbox],
                'transform': [round(v, 4) for v in self.transform],
                'px_size': list(self.px_size), 'occurrence': self.occurrence}


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def image_infos(page: fitz.Page) -> List[Dict]:
    """``page.get_image_info(xrefs=True)`` without its cost: with ``xrefs=True`` PyMuPDF hashes
    every image (~0.1 s per scanned page, a minute for a book). The xref is found from the
    page's image list by pixel size instead; a page where two different images share a size
    falls back to the slow call. Inline images get xref 0.

    >>> d = fitz.open(); p = d.new_page()
    >>> pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 4, 3), False); pix.clear_with(200)
    >>> x = p.insert_image(fitz.Rect(10, 10, 50, 40), pixmap=pix)
    >>> [(i['xref'] == x, [round(v) for v in i['bbox']]) for i in image_infos(p)]
    [(True, [10, 10, 50, 40])]
    """
    infos = page.get_image_info()
    sizes: Dict[Tuple[int, int], set] = {}
    for img in page.get_images(full=True):
        sizes.setdefault((int(img[2]), int(img[3])), set()).add(int(img[0]))
    if any(len(v) > 1 for v in sizes.values()):
        return page.get_image_info(xrefs=True)
    out = []
    for info in infos:
        xs = sizes.get((int(info.get('width', 0)), int(info.get('height', 0))))
        d = dict(info)
        d['xref'] = next(iter(xs)) if xs else 0
        out.append(d)
    return out


def pixmap_to_ndarray(pix: fitz.Pixmap) -> np.ndarray:
    """Pixmap -> uint8 RGB or RGBA array (copied)."""
    if pix.colorspace is not None and pix.colorspace.n not in (1, 3):
        pix = fitz.Pixmap(fitz.csRGB, pix)
    elif pix.colorspace is not None and pix.colorspace.n == 1:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return arr.copy()


class PdfDocument:
    def __init__(self, path: str):
        self.path = path
        self._local = threading.local()
        doc = self.handle()
        self.page_count = doc.page_count
        self._xref_usage: Optional[Counter] = None

    def handle(self) -> fitz.Document:
        doc = getattr(self._local, 'doc', None)
        if doc is None or doc.is_closed:
            doc = fitz.open(self.path)
            self._local.doc = doc
        return doc

    def close(self) -> None:
        doc = getattr(self._local, 'doc', None)
        if doc is not None and not doc.is_closed:
            doc.close()

    def page(self, idx: int) -> fitz.Page:
        return self.handle()[idx]

    def page_size(self, idx: int) -> Tuple[float, float]:
        """Size of the *unrotated* page. All project coordinates (text layer, images, boxes,
        redaction, TextWriter, insert_image) live in that space; only display applies /Rotate."""
        r = unrotated_rect(self.page(idx))
        return float(r.width), float(r.height)

    def page_rotation(self, idx: int) -> int:
        return int(self.page(idx).rotation)

    def images(self, idx: int) -> List[ImageInfo]:
        page = self.page(idx)
        out: List[ImageInfo] = []
        seen: Counter = Counter()
        for info in image_infos(page):
            xref = int(info.get('xref') or 0)
            if xref <= 0:
                continue  # inline images cannot be replaced; ignored for inpainting
            bbox = [float(v) for v in info['bbox']]
            if bbox[2] - bbox[0] < 1 or bbox[3] - bbox[1] < 1:
                continue
            out.append(ImageInfo(xref=xref, bbox=bbox, transform=[float(v) for v in info['transform']],
                                 px_size=(int(info['width']), int(info['height'])), occurrence=seen[xref]))
            seen[xref] += 1
        return out

    def xref_usage(self) -> Counter:
        """How many placements each image xref has in the whole document."""
        if self._xref_usage is None:
            c: Counter = Counter()
            doc = self.handle()
            for p in doc:
                for info in image_infos(p):
                    if info.get('xref'):
                        c[int(info['xref'])] += 1
            self._xref_usage = c
        return self._xref_usage

    def extract_image(self, xref: int) -> np.ndarray:
        """Embedded image at native resolution as RGB (or RGBA when it has an SMask)."""
        doc = self.handle()
        pix = fitz.Pixmap(doc, xref)
        rgb = pixmap_to_ndarray(fitz.Pixmap(pix, 0) if pix.alpha else pix)
        if rgb.shape[2] == 4:
            rgb = rgb[..., :3]
        smask = doc.xref_get_key(xref, 'SMask')
        if smask and smask[0] == 'xref':
            try:
                mpix = fitz.Pixmap(doc, int(smask[1].split()[0]))
                alpha = np.frombuffer(mpix.samples, dtype=np.uint8).reshape(mpix.height, mpix.width, mpix.n)[..., 0]
                if alpha.shape[:2] == rgb.shape[:2]:
                    return np.dstack([rgb, alpha]).copy()
            except Exception:
                pass
        return rgb

    def render_page(self, idx: int, dpi: float = 144, clip=None) -> np.ndarray:
        """Raster of the unrotated page (``clip`` in unrotated points), so raster px map to
        project coordinates by the dpi scale alone."""
        return pixmap_to_ndarray(unrotated_pixmap(self.page(idx), dpi, clip))


def unrotated_rect(page: fitz.Page) -> fitz.Rect:
    """
    >>> d = fitz.open(); p = d.new_page(width=200, height=300); p.set_rotation(90)
    >>> tuple(p.rect), tuple(unrotated_rect(p))
    ((0.0, 0.0, 300.0, 200.0), (0.0, 0.0, 200.0, 300.0))
    """
    return (page.rect * page.derotation_matrix).normalize()


def unrotated_pixmap(page: fitz.Page, dpi: float, clip=None) -> fitz.Pixmap:
    rot = page.rotation
    if not rot:
        return page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False, clip=clip)
    # MuPDF applies /Rotate when rendering; drop it temporarily on this in-memory handle
    page.set_rotation(0)
    try:
        return page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False, clip=clip)
    finally:
        page.set_rotation(rot)
