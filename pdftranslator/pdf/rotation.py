"""Rotated text blocks (pages with /Rotate, sideways text) — pure geometry, no PyMuPDF.

Project space is the *unrotated* page (W x H, origin top-left, y down). A block's ``angle``
(0/90/180/270) is the direction of its text baseline in that space, using PyMuPDF's line
``dir`` convention: (1, 0) -> 0, (0, -1) -> 90 (text runs upward), (-1, 0) -> 180,
(0, 1) -> 270. A page with ``/Rotate a`` shows ``angle == a`` text upright.

The *frame* of an angle is the space in which that text is horizontal: it is exactly the
displayed space of the page as if it had ``/Rotate angle`` (PyMuPDF ``rotation_matrix``).
Fitting and layout run in the frame; results are mapped back.

>>> to_frame([100, 200, 150, 260], 595, 842, 90)
[582.0, 100.0, 642.0, 150.0]
>>> from_frame(to_frame([100, 200, 150, 260], 595, 842, 270), 595, 842, 270)
[100.0, 200.0, 150.0, 260.0]
>>> frame_size(595, 842, 90), angle_from_dir(0.0, -1.0), angle_from_dir(0.7, -0.7)
((842, 595), 90, None)
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

ANGLES = (0, 90, 180, 270)


def norm_angle(a) -> int:
    try:
        a = int(round(float(a or 0) / 90.0)) * 90 % 360
    except (TypeError, ValueError):
        return 0
    return a


def angle_from_dir(dx: float, dy: float, tol: float = 1e-3) -> Optional[int]:
    """PyMuPDF line ``dir`` -> 0/90/180/270, ``None`` for skewed text."""
    if abs(dy) < tol and dx > 0:
        return 0
    if abs(dx) < tol and dy < 0:
        return 90
    if abs(dy) < tol and dx < 0:
        return 180
    if abs(dx) < tol and dy > 0:
        return 270
    return None


def angle_from_vector(dx: float, dy: float) -> int:
    """Dominant axis of a direction vector (e.g. an image's x axis) -> 0/90/180/270."""
    if abs(dx) >= abs(dy):
        return 0 if dx >= 0 else 180
    return 90 if dy < 0 else 270


def frame_size(w: float, h: float, a: int) -> Tuple[float, float]:
    return (h, w) if a in (90, 270) else (w, h)


def point_to_frame(x: float, y: float, w: float, h: float, a: int) -> Tuple[float, float]:
    if a == 90:
        return h - y, x
    if a == 180:
        return w - x, h - y
    if a == 270:
        return y, w - x
    return x, y


def point_from_frame(fx: float, fy: float, w: float, h: float, a: int) -> Tuple[float, float]:
    if a == 90:
        return fy, h - fx
    if a == 180:
        return w - fx, h - fy
    if a == 270:
        return w - fy, fx
    return fx, fy


def _rect(pts) -> List[float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def to_frame(r: Sequence[float], w: float, h: float, a: int) -> List[float]:
    if not a:
        return [float(v) for v in r]
    return _rect([point_to_frame(r[0], r[1], w, h, a), point_to_frame(r[2], r[3], w, h, a)])


def from_frame(r: Sequence[float], w: float, h: float, a: int) -> List[float]:
    if not a:
        return [float(v) for v in r]
    return _rect([point_from_frame(r[0], r[1], w, h, a), point_from_frame(r[2], r[3], w, h, a)])


def rot_px(img, a: int):
    """Unrotated raster -> frame raster (numpy array, rows = y)."""
    import numpy as np
    return np.rot90(img, k=-(norm_angle(a) // 90)) if a else img
