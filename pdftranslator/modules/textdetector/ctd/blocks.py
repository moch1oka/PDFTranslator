"""Text-line grouping for the comic text detector (port of BT ``utils/textblock.py``).

BT's ctd post-processing (``group_output`` and helpers) works on its big ``TextBlock``
domain object. Only the geometry part is needed here, so ``TextBlock`` below is a slim
stand-in with the attributes/methods the ported functions use; the detector wrapper
(``detector_ctd.py``) converts the result to ``PdfTextBlock``.

Change from BT: ``shapely.Polygon.intersects`` is replaced by an OpenCV convex
intersection (text-line quads are convex), so this file needs only numpy + cv2.

>>> blks = ([[10, 10, 110, 60]], [0], [0.9])
>>> lines = [np.array([[12, 12], [108, 12], [108, 30], [12, 30]]),
...          np.array([[12, 36], [100, 36], [100, 56], [12, 56]])]
>>> out = group_output(blks, lines, 200, 100)
>>> len(out), len(out[0].lines), out[0].vertical, out[0].language
(1, 2, False, 'eng')
"""
from __future__ import annotations

import json
import math
import os
import os.path as osp
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from pdftranslator.utils.imgproc_utils import rotate_polygons, union_area, xywh2xyxypoly

LANG_LIST = ['eng', 'ja', 'unknown']
IMG_EXT = ['.bmp', '.jpg', '.png', '.jpeg', '.webp']


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return json.JSONEncoder.default(self, obj)


def find_all_imgs(img_dir: str, abs_path: bool = False, sort: bool = False) -> List[str]:
    out = [osp.join(img_dir, f) if abs_path else f for f in os.listdir(img_dir)
           if Path(f).suffix.lower() in IMG_EXT]
    return sorted(out) if sort else out


def polys_intersect(a, b) -> bool:
    """Convex quads touch/overlap (replaces ``shapely Polygon(a).intersects(Polygon(b))``).

    >>> polys_intersect([[0, 0], [2, 0], [2, 2], [0, 2]], [[1, 1], [3, 1], [3, 3], [1, 3]])
    True
    >>> polys_intersect([[0, 0], [2, 0], [2, 2], [0, 2]], [[5, 5], [6, 5], [6, 6], [5, 6]])
    False
    """
    pa = cv2.convexHull(np.asarray(a, np.float32).reshape(-1, 1, 2))
    pb = cv2.convexHull(np.asarray(b, np.float32).reshape(-1, 1, 2))
    area, _ = cv2.intersectConvexConvex(pa, pb)
    if area > 0:
        return True
    # zero-area contact (shared edge/vertex): some vertex lies on or inside the other quad
    return any(cv2.pointPolygonTest(q, (float(x), float(y)), False) >= 0
               for p, q in ((pa, pb), (pb, pa)) for x, y in p.reshape(-1, 2))


def sort_pnts(pts: np.ndarray):
    """BT ``textlines_merge.sort_pnts``: order a quad's points, report verticality."""
    if isinstance(pts, list):
        pts = np.array(pts)
    assert isinstance(pts, np.ndarray) and pts.shape == (4, 2)
    pairwise_vec = (pts[:, None] - pts[None]).reshape((16, -1))
    pairwise_vec_norm = np.linalg.norm(pairwise_vec, axis=1)
    vec_norm_sort_ids = np.argsort(pairwise_vec_norm)
    long_side_ids = vec_norm_sort_ids[[8, 10]]
    pairwise_vec_norm_sorted = pairwise_vec_norm[vec_norm_sort_ids]
    long_side_vecs = pairwise_vec[long_side_ids]
    inner_prod = (long_side_vecs[0] * long_side_vecs[1]).sum()
    if inner_prod < 0:
        long_side_vecs[0] = -long_side_vecs[0]
    struc_vec = np.abs(long_side_vecs.mean(axis=0))
    is_vertical = bool(struc_vec[0] * 1.2 <= struc_vec[1])
    if len(set(pairwise_vec_norm_sorted[4: 12])) == 1:  # is square
        is_vertical = False

    if is_vertical:
        pts = pts[np.argsort(pts[:, 1])]
        pts = pts[[*np.argsort(pts[:2, 0]), *np.argsort(pts[2:, 0])[::-1] + 2]]
        return pts, is_vertical
    pts = pts[np.argsort(pts[:, 0])]
    pts_sorted = np.zeros_like(pts)
    pts_sorted[[0, 3]] = sorted(pts[[0, 1]], key=lambda x: x[1])
    pts_sorted[[1, 2]] = sorted(pts[[2, 3]], key=lambda x: x[1])
    return pts_sorted, is_vertical


class TextBlock:
    """Geometry subset of BT's ``TextBlock`` (same attribute names)."""

    def __init__(self, xyxy, lines=None, language: str = 'unknown', vertical: bool = False,
                 font_size: float = -1, distance=None, angle: int = 0, vec=None, norm: float = -1,
                 merged: bool = False, src_is_vertical: bool = False):
        self.xyxy = [int(v) for v in xyxy]
        self.lines = list(lines) if lines is not None else []
        self.language = language
        self.vertical = vertical
        self.font_size = font_size
        self.distance = distance
        self.angle = angle
        self.vec = vec
        self.norm = norm
        self.merged = merged
        self.src_is_vertical = src_is_vertical
        self._detected_font_size = -1

    def adjust_bbox(self, with_bbox=False, x_range=None, y_range=None):
        lines = self.lines_array().astype(np.int32)
        if with_bbox:
            self.xyxy[0] = min(lines[..., 0].min(), self.xyxy[0])
            self.xyxy[1] = min(lines[..., 1].min(), self.xyxy[1])
            self.xyxy[2] = max(lines[..., 0].max(), self.xyxy[2])
            self.xyxy[3] = max(lines[..., 1].max(), self.xyxy[3])
        else:
            self.xyxy[0] = lines[..., 0].min()
            self.xyxy[1] = lines[..., 1].min()
            self.xyxy[2] = lines[..., 0].max()
            self.xyxy[3] = lines[..., 1].max()
        self.xyxy = [int(v) for v in self.xyxy]
        if x_range is not None:
            self.xyxy[0] = int(np.clip(self.xyxy[0], x_range[0], x_range[1]))
            self.xyxy[2] = int(np.clip(self.xyxy[2], x_range[0], x_range[1]))
        if y_range is not None:
            self.xyxy[1] = int(np.clip(self.xyxy[1], y_range[0], y_range[1]))
            self.xyxy[3] = int(np.clip(self.xyxy[3], y_range[0], y_range[1]))

    def sort_lines(self):
        if self.distance is not None:
            idx = np.argsort(self.distance)
            self.distance = self.distance[idx]
            self.lines = np.array(self.lines, dtype=np.int32)[idx].tolist()

    def lines_array(self, dtype=np.float64):
        return np.array(self.lines, dtype=dtype)

    def center(self) -> np.ndarray:
        xyxy = np.array(self.xyxy)
        return (xyxy[:2] + xyxy[2:]) / 2

    def unrotated_polygons(self, ids=None):
        angled = self.angle != 0
        center = self.center()
        polygons = self.lines_array().reshape(-1, 8)
        if ids is not None:
            polygons = polygons[ids]
        if angled:
            polygons = rotate_polygons(center, polygons, self.angle)
        return angled, center, polygons

    def min_rect(self, rotate_back=True, ids=None) -> np.ndarray:
        angled, center, polygons = self.unrotated_polygons(ids=ids)
        min_x, min_y = polygons[:, ::2].min(), polygons[:, 1::2].min()
        max_x, max_y = polygons[:, ::2].max(), polygons[:, 1::2].max()
        min_bbox = np.array([[min_x, min_y, max_x, min_y, max_x, max_y, min_x, max_y]])
        if angled and rotate_back:
            min_bbox = rotate_polygons(center, min_bbox, -self.angle)
        return min_bbox.reshape(-1, 4, 2).astype(np.int64)

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        return self.lines[idx]

    def to_dict(self):
        return dict(vars(self))


# ---- BT group_output pipeline (verbatim except Polygon.intersects) -----------------
def sort_regions(regions: List[TextBlock], right_to_left=None) -> List[TextBlock]:
    # from manga image translator: right to left, top to bottom
    nr = len(regions)
    if right_to_left is None and nr > 0:
        nv = sum(1 for r in regions if r.vertical)
        right_to_left = nv / nr > 0

    sorted_regions = []
    for region in sorted(regions, key=lambda region: region.center()[1]):
        for i, sorted_region in enumerate(sorted_regions):
            if region.center()[1] > sorted_region.xyxy[3]:
                continue
            if region.center()[1] < sorted_region.xyxy[1]:
                sorted_regions.insert(i + 1, region)
                break
            # y center of region inside sorted_region so sort by x instead
            if right_to_left and region.center()[0] > sorted_region.center()[0]:
                sorted_regions.insert(i, region)
                break
            if not right_to_left and region.center()[0] < sorted_region.center()[0]:
                sorted_regions.insert(i, region)
                break
        else:
            sorted_regions.append(region)
    return sorted_regions


def examine_textblk(blk: TextBlock, im_w: int, im_h: int, sort: bool = False) -> None:
    lines = blk.lines_array()
    middle_pnts = (lines[:, [1, 2, 3, 0]] + lines) / 2
    vec_v = middle_pnts[:, 2] - middle_pnts[:, 0]   # vertical vectors of textlines
    vec_h = middle_pnts[:, 1] - middle_pnts[:, 3]   # horizontal vectors of textlines
    center_pnts = (lines[:, 0] + lines[:, 2]) / 2
    v = np.sum(vec_v, axis=0)
    h = np.sum(vec_h, axis=0)
    norm_v, norm_h = np.linalg.norm(v), np.linalg.norm(h)
    vertical = blk.src_is_vertical
    if vertical:
        primary_vec, primary_norm = v, norm_v
        distance_vectors = center_pnts - np.array([[im_w, 0]], dtype=np.float64)
        font_size = int(round(norm_h / len(lines)))
    else:
        primary_vec, primary_norm = h, norm_h
        distance_vectors = center_pnts - np.array([[0, 0]], dtype=np.float64)
        font_size = int(round(norm_v / len(lines)))

    rotation_angle = int(math.atan2(primary_vec[1], primary_vec[0]) / math.pi * 180)
    distance = np.linalg.norm(distance_vectors, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        cosv = np.einsum('ij, j->i', distance_vectors, primary_vec) / (distance * primary_norm)
    rad_matrix = np.arccos(np.clip(np.nan_to_num(cosv), -1, 1))
    distance = np.abs(np.sin(rad_matrix) * distance)
    blk.lines = lines.astype(np.int32).tolist()
    blk.distance = distance
    blk.angle = rotation_angle
    if vertical:
        blk.angle -= 90
    if abs(blk.angle) < 3:
        blk.angle = 0
    blk.font_size = font_size
    blk.vec = primary_vec
    blk.norm = primary_norm
    if sort:
        blk.sort_lines()


def try_merge_textline(blk: TextBlock, blk2: TextBlock, fntsize_tol=1.7, distance_tol=2, canvas=None) -> bool:
    if blk2.merged:
        return False
    fntsize_div = blk.font_size / max(blk2.font_size, 1e-6)
    num_l1, num_l2 = len(blk), len(blk2)
    fntsz_avg = (blk.font_size * num_l1 + blk2.font_size * num_l2) / (num_l1 + num_l2)
    vec_prod = blk.vec @ blk2.vec
    vec_sum = blk.vec + blk2.vec
    cos_vec = vec_prod / max(blk.norm * blk2.norm, 1e-6)
    minrect1 = blk.min_rect(ids=[-1])[0]
    xyxy1 = [*minrect1[0], *minrect1[2]]
    minrect2 = blk2.min_rect(ids=[0])[0]
    xyxy2 = [*minrect2[0], *minrect2[2]]
    distance_x = max(xyxy1[0], xyxy2[0]) - min(xyxy1[2], xyxy2[2])
    distance_y = max(xyxy1[1], xyxy2[1]) - min(xyxy1[3], xyxy2[3])
    w1 = max(xyxy1[2] - xyxy1[0], 1)
    w2 = max(xyxy2[2] - xyxy2[0], 1)
    h1 = max(xyxy1[3] - xyxy1[1], 1)
    h2 = max(xyxy2[3] - xyxy2[1], 1)

    if not polys_intersect(blk.lines[-1], blk2.lines[0]):
        if blk.vertical:
            if distance_y > 0:
                return False
            if distance_x > fntsz_avg * 0.8:
                return False
            if abs(distance_y) / min(h1, h2) < 0.4:
                return False
        else:
            if distance_x > 0:
                return False
            fntsz_thr = 0.6 if fntsz_avg < 24 else 0.5
            if distance_y > fntsz_avg * fntsz_thr:
                return False
            if abs(distance_x) / min(w1, w2) < 0.3:
                return False
        if fntsize_div > fntsize_tol or 1 / max(fntsize_div, 1e-6) > fntsize_tol:
            return False
        if abs(cos_vec) < 0.866:   # cos30
            return False

    for line in blk2.lines:
        blk.lines.append(line)
    blk.vec = vec_sum
    blk.angle = int(round(np.rad2deg(math.atan2(vec_sum[1], vec_sum[0]))))
    if blk.vertical:
        blk.angle -= 90
    blk.norm = np.linalg.norm(vec_sum)
    blk.distance = np.append(blk.distance, blk2.distance[-1])
    blk.font_size = fntsz_avg
    blk2.merged = True
    return True


def merge_textlines(blk_list: List[TextBlock], canvas=None, fntsize_tol=1.7) -> List[TextBlock]:
    if len(blk_list) < 2:
        return blk_list
    merged_list = []
    for ii, current_blk in enumerate(blk_list):
        if current_blk.merged:
            continue
        for blk in blk_list[ii + 1:]:
            try_merge_textline(current_blk, blk, canvas=canvas, fntsize_tol=fntsize_tol)
        merged_list.append(current_blk)
    for blk in merged_list:
        blk.adjust_bbox(with_bbox=False)
    return merged_list


def group_output(blks, lines, im_w, im_h, mask: Optional[np.ndarray] = None, sort_blklist=True,
                 canvas=None) -> List[TextBlock]:
    blk_list: List[TextBlock] = []
    scattered_lines = {'ver': [], 'hor': []}
    for bbox, cls, conf in zip(*blks):
        blk_list.append(TextBlock(bbox, language=LANG_LIST[int(cls)]))

    # step1: filter & assign lines to textblocks
    bbox_score_thresh = 0.4
    mask_score_thresh = 0.1
    for line in lines:
        line, is_vertical = sort_pnts(line)
        bx1, bx2 = line[:, 0].min(), line[:, 0].max()
        by1, by2 = line[:, 1].min(), line[:, 1].max()
        bbox_score, bbox_idx = -1, -1
        line_area = max((by2 - by1) * (bx2 - bx1), 1e-6)
        for jj, blk in enumerate(blk_list):
            score = union_area(blk.xyxy, [bx1, by1, bx2, by2]) / line_area
            if bbox_score < score:
                bbox_score, bbox_idx = score, jj
        if bbox_score > bbox_score_thresh:
            blk_list[bbox_idx].lines.append(line)
            blk_list[bbox_idx].adjust_bbox(with_bbox=True)
        else:   # no textblock: keep the line if there is "enough" text mask
            if mask is not None:
                mask_score = mask[int(by1): int(by2), int(bx1): int(bx2)].mean() / 255
                if not mask_score >= mask_score_thresh:
                    continue
            blk = TextBlock([bx1, by1, bx2, by2], [line])
            blk.vertical = blk.src_is_vertical = is_vertical
            examine_textblk(blk, im_w, im_h, sort=False)
            scattered_lines['ver' if blk.vertical else 'hor'].append(blk)

    # step2: filter textblocks, sort textlines
    final_blk_list = []
    for blk in blk_list:
        if len(blk.lines) == 0:
            bx1, by1, bx2, by2 = blk.xyxy
            if mask is not None:
                mask_score = mask[by1: by2, bx1: bx2].mean() / 255
                if not mask_score >= mask_score_thresh:
                    continue
            xywh = np.array([[bx1, by1, bx2 - bx1, by2 - by1]])
            blk.lines = xywh2xyxypoly(xywh).reshape(-1, 4, 2).tolist()
        else:
            blk.adjust_bbox(with_bbox=False)
        examine_textblk(blk, im_w, im_h, sort=True)
        textblock_splitted = len(blk.lines) > 1 and (blk.language == 'ja' or blk.vertical)
        if not textblock_splitted:
            blk.adjust_bbox(with_bbox=True)
        final_blk_list.append(blk)

    _final_blk_list = []
    for blk in final_blk_list:
        if blk.vertical:
            scattered_lines['ver'].append(blk)
        else:
            _final_blk_list.append(blk)
    final_blk_list = _final_blk_list

    # step3: merge scattered lines, sort textblocks by "grid"
    scattered_lines['ver'].sort(key=lambda blk: blk.center()[0], reverse=True)
    scattered_lines['hor'].sort(key=lambda blk: blk.center()[1])
    final_blk_list += merge_textlines(scattered_lines['hor'], canvas=canvas, fntsize_tol=2.0)
    final_blk_list += merge_textlines(scattered_lines['ver'])
    if sort_blklist:
        final_blk_list = sort_regions(final_blk_list)
    for blk in final_blk_list:
        blk.distance = None

    if len(final_blk_list) > 1:   # drop blocks >90% inside an earlier one
        _final_blks = [final_blk_list[0]]
        for blk in final_blk_list[1:]:
            ax1, ay1, ax2, ay2 = blk.xyxy
            keep_blk = True
            aarea = (ax2 - ax1) * (ay2 - ay1) + 1e-6
            for eb in _final_blks:
                bx1, by1, bx2, by2 = eb.xyxy
                x1, y1, x2, y2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
                if y2 < y1 or x2 < x1:
                    continue
                if (y2 - y1) * (x2 - x1) / aarea > 0.9:
                    keep_blk = False
                    break
            if keep_blk:
                _final_blks.append(blk)
        final_blk_list = _final_blks

    for blk in final_blk_list:
        blk._detected_font_size = blk.font_size
    return final_blk_list
