"""All coordinate conversions live here (spec 3.3).

Systems:
- page pt   : PyMuPDF page space, origin top-left, units = 1/72 inch (canonical, stored in JSON)
- image px  : pixel space of an embedded image (detector / OCR / inpaint run here)
- raster px : pixel space of a page rendered at ``dpi`` (display, optional full-page detection)

An embedded image's ``transform`` (from ``page.get_image_info``) maps the unit square to the
page: image pixel (u, v) -> unit (u / W, v / H) -> page pt via the matrix.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

Matrix6 = Sequence[float]  # (a, b, c, d, e, f)


def _apply(m: Matrix6, x: float, y: float) -> Tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def _invert(m: Matrix6) -> Tuple[float, ...]:
    a, b, c, d, e, f = m
    det = a * d - b * c
    if abs(det) < 1e-12:
        raise ValueError('singular image transform')
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    ie = -(ia * e + ic * f)
    if_ = -(ib * e + id_ * f)
    return ia, ib, ic, id_, ie, if_


def img_px_to_pt(transform: Matrix6, px_size: Tuple[int, int], pts: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    w, h = px_size
    return [_apply(transform, u / w, v / h) for u, v in pts]


def img_rect_to_pt(transform: Matrix6, px_size: Tuple[int, int], rect: Sequence[float]) -> List[float]:
    x0, y0, x1, y1 = rect
    pts = img_px_to_pt(transform, px_size, [(x0, y0), (x1, y0), (x0, y1), (x1, y1)])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def pt_rect_to_img_px(transform: Matrix6, px_size: Tuple[int, int], rect: Sequence[float], clip: bool = True) -> List[int]:
    inv = _invert(transform)
    w, h = px_size
    x0, y0, x1, y1 = rect
    pts = [_apply(inv, x, y) for x, y in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]]
    us = [p[0] * w for p in pts]
    vs = [p[1] * h for p in pts]
    e = 1e-6  # float noise from the matrix inverse must not grow the rect by a pixel
    r = [int(np.floor(min(us) + e)), int(np.floor(min(vs) + e)), int(np.ceil(max(us) - e)), int(np.ceil(max(vs) - e))]
    if clip:
        r = [max(0, r[0]), max(0, r[1]), min(w, r[2]), min(h, r[3])]
    return r


def pt_poly_to_img_px(transform: Matrix6, px_size: Tuple[int, int], pts: Iterable[Tuple[float, float]]) -> np.ndarray:
    inv = _invert(transform)
    w, h = px_size
    return np.array([[_apply(inv, x, y)[0] * w, _apply(inv, x, y)[1] * h] for x, y in pts], dtype=np.float32)


def raster_scale(dpi: float) -> float:
    return dpi / 72.0


def pt_to_raster_px(dpi: float, rect: Sequence[float]) -> List[float]:
    s = raster_scale(dpi)
    return [v * s for v in rect]


def raster_px_to_pt(dpi: float, rect: Sequence[float]) -> List[float]:
    s = raster_scale(dpi)
    return [v / s for v in rect]
