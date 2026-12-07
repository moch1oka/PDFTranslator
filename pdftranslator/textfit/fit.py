"""Fit translations into their boxes (spec 2.5 / design doc 02 §9.2).

Per box, in order: (0) layout as is; (1) widen along the line direction according to the
alignment until the nearest obstacle (other boxes, images, page margin); (2) shrink line
spacing (vertical text: letter spacing) down to the "ỵ"/"Ổ" minimum; (3) grow the box and
push the obstacles below it (vertical: to the right) by linear translation, chained;
(4) if anything is pushed outside the page, revert every change made for this box and mark
it with a yellow caution. Font size is never reduced.

Vertical text is handled by running the same code on transposed rectangles.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from pdftranslator.utils.textblock import PdfTextBlock, intersection_area

from .layout import LayoutResult, layout_block
from .metrics import FontNotFound, TextMeasure, resolve_font_path
from .pitch import min_line_spacing

EPS = 0.01
Rect = List[float]


@dataclass
class FitOptions:
    page_w: float
    page_h: float
    margin: float = 18.0
    step: float = 0.01
    default_font_path: str = ''
    reset: bool = True       # start from the original geometry (deterministic full-page fit)
    refit_manual: bool = False


@dataclass
class FitReport:
    fitted: List[str] = field(default_factory=list)
    reverted: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    missing_glyph: List[str] = field(default_factory=list)


def _T(r: Sequence[float], vertical: bool) -> Rect:
    return [r[1], r[0], r[3], r[2]] if vertical else list(r)


def _overlap(a0, a1, b0, b1) -> float:
    return min(a1, b1) - max(a0, b0)


def block_font_path(blk: PdfTextBlock, default_font_path: str) -> str:
    return resolve_font_path(blk.font_file, default_font_path, blk.bold, blk.italic)


def layout_for_block(blk: PdfTextBlock, default_font_path: str = '', box: Optional[Sequence[float]] = None,
                     line_spacing: Optional[float] = None, letter_spacing: Optional[float] = None) -> LayoutResult:
    return layout_block(
        blk.translation, box if box is not None else blk.xyxy,
        align=blk.align, size=blk.font_size,
        line_spacing=blk.line_spacing if line_spacing is None else line_spacing,
        letter_spacing=blk.letter_spacing if letter_spacing is None else letter_spacing,
        direction=blk.direction, font_path=block_font_path(blk, default_font_path))


class _PageGeom:
    """Mutable rectangles of every object on the page, keyed by id."""

    def __init__(self, blocks: List[PdfTextBlock], images: List[Dict], reset: bool, refit_manual: bool):
        self.rects: Dict[str, Rect] = {}
        self.kind: Dict[str, str] = {}
        self.fixed: set = set()
        for b in blocks:
            use_orig = reset and not b.locked and (b.fit_state != 'manual' or refit_manual)
            self.rects[b.id] = list(b.orig_xyxy if use_orig and b.orig_xyxy else b.xyxy)
            self.kind[b.id] = 'block'
            # locked, or PDF text that is not re-drawn (kept / untranslated): its glyphs stay
            # where they are, so moving its box would only hide an overlap
            if b.locked or (b.source == 'pdf_text' and not b.translation.strip()):
                self.fixed.add(b.id)
        for im in images:
            key = f"img:{im['xref']}:{im.get('occurrence', 0)}"
            r = im['bbox'] if reset or not im.get('moved_to') else im['moved_to']
            self.rects[key] = list(r)
            self.kind[key] = 'image'
        # blocks that live inside an image move together with it
        self.children: Dict[str, List[str]] = {}
        for k, r in self.rects.items():
            if self.kind[k] != 'image':
                continue
            area = (r[2] - r[0]) * (r[3] - r[1])
            for b in blocks:
                ba = max(1e-6, b.area())
                if intersection_area(self.rects[b.id], r) / ba >= 0.8 and ba < area:
                    self.children.setdefault(k, []).append(b.id)

    def snapshot(self) -> Dict[str, Rect]:
        return copy.deepcopy(self.rects)

    def restore(self, snap: Dict[str, Rect]) -> None:
        self.rects = copy.deepcopy(snap)


def _containers(geom: _PageGeom, bid: str) -> set:
    r = geom.rects[bid]
    return {k for k, v in geom.rects.items() if geom.kind[k] == 'image' and intersection_area(r, v) > 0}


def _widen(geom: _PageGeom, bid: str, align: str, vertical: bool, opts: FitOptions, exclude: set,
           gap: float = 0.0) -> Rect:
    """Widen along the line direction until ``gap`` before the nearest obstacle in the box's
    band (two labels widened edge to edge read as one: "...(hình Trục ngắn").

    >>> g = _PageGeom([], [], True, False)
    >>> g.rects = {'a': [369, 407, 467, 426], 'b': [470, 407, 508, 418]}; g.kind = {'a': 'block', 'b': 'block'}
    >>> _widen(g, 'a', 'left', False, FitOptions(page_w=595, page_h=842), set(), gap=2.7)
    [369, 407, 467.3, 426]
    """
    r = _T(geom.rects[bid], vertical)
    page_main = opts.page_h if vertical else opts.page_w
    lo_lim, hi_lim = opts.margin, page_main - opts.margin
    lo_lim = min(lo_lim, r[0])
    hi_lim = max(hi_lim, r[2])
    for k, v in geom.rects.items():
        if k == bid or k in exclude:
            continue
        t = _T(v, vertical)
        if _overlap(r[1], r[3], t[1], t[3]) <= EPS:
            continue  # not in the same band
        if t[0] >= r[2] - EPS:
            hi_lim = min(hi_lim, max(r[2], t[0] - gap))
        elif t[2] <= r[0] + EPS:
            lo_lim = max(lo_lim, min(r[0], t[2] + gap))
    if align == 'right' and not vertical:
        r[0] = lo_lim
    elif align == 'center' and not vertical:
        room = min(r[0] - lo_lim, hi_lim - r[2])
        r[0] -= room
        r[2] += room
    else:  # left, justify, vertical (top)
        r[2] = hi_lim
    return _T(r, vertical)


def _push_chain(geom: _PageGeom, bid: str, old: Rect, new: Rect, vertical: bool, exclude: set,
                keep_gap: float = 0.0) -> bool:
    """Push objects that are in the way after ``bid`` along the stack axis (linear shift),
    then whatever those collide with. An object is "in the way" when it would end up closer
    than ``min(original gap, keep_gap)`` to the pusher. False if a locked block must move.

    One pass in stack order: a pusher always starts before what it pushes, so every object
    is moved once, by the largest shift any earlier-moved object asks for (re-queuing each
    object per pusher grew ~2^n on dense pages).

    >>> g = _PageGeom([], [], True, False)
    >>> g.rects = {f'b{i}': [0, 10 * i, 50, 10 * i + 8] for i in range(60)}
    >>> g.kind = {k: 'block' for k in g.rects}
    >>> _push_chain(g, 'b0', [0, 0, 50, 8], [0, 0, 50, 13], False, set(), keep_gap=2)
    True
    >>> g.rects['b1'][1], g.rects['b59'][1]
    (15, 595)

    A box starting slightly inside the pusher (overlapping OCR boxes) is pushed too; one
    beside it (same top) is not:

    >>> g.rects = {'a': [0, 0, 100, 19], 'b': [10, 18.6, 90, 40], 'c': [120, 0, 200, 19]}
    >>> g.kind = {k: 'block' for k in g.rects}
    >>> _push_chain(g, 'a', [0, 0, 100, 19], [0, 0, 100, 32], False, set(), keep_gap=2)
    True
    >>> g.rects['b'][1], g.rects['c'][1]
    (31.6, 0)
    """
    pushers: List[Tuple[Rect, Rect]] = [(_T(old, vertical), _T(new, vertical))]
    moved_children = set()
    cands = [k for k in geom.rects if k != bid and k not in exclude]
    cands.sort(key=lambda k: (_T(geom.rects[k], vertical)[1], _T(geom.rects[k], vertical)[0]))
    for k in cands:
        if k in moved_children:
            continue
        t = _T(geom.rects[k], vertical)
        need_top = None
        for o, n in pushers:
            if _overlap(n[0], n[2], t[0], t[2]) <= EPS:
                continue
            # was not after the pusher (OCR boxes of consecutive lines often overlap a little,
            # so up to 30% of the pusher's height still counts as "after")
            if t[1] < o[3] - max(EPS, 0.3 * (o[3] - o[1])) or t[1] + t[3] <= o[1] + o[3]:
                continue
            # keep the original gap (capped at keep_gap); an original overlap stays an overlap,
            # or every pushed line of a stack would add it again down the page
            nt_ = n[3] + min(t[1] - o[3], keep_gap)
            if t[1] < nt_ - EPS and (need_top is None or nt_ > need_top):
                need_top = nt_
        if need_top is None:
            continue
        if k in geom.fixed:
            return False
        shift = need_top - t[1]
        nt = [t[0], t[1] + shift, t[2], t[3] + shift]
        geom.rects[k] = _T(nt, vertical)
        pushers.append((t, nt))
        for child in geom.children.get(k, []):
            if child == bid:
                continue
            c = _T(geom.rects[child], vertical)
            geom.rects[child] = _T([c[0], c[1] + shift, c[2], c[3] + shift], vertical)
            moved_children.add(child)
    return True


def _inside_page(geom: _PageGeom, before: Dict[str, Rect], vertical: bool, opts: FitOptions) -> bool:
    limit = (opts.page_w if vertical else opts.page_h) - opts.margin
    for k, r in geom.rects.items():
        if r == before.get(k):
            continue
        t = _T(r, vertical)
        if t[3] > limit + EPS:
            return False
    return True


def _grow_into_free_space(geom: _PageGeom, bid: str, box: Rect, res: LayoutResult, vertical: bool,
                          exclude: set, slack: float) -> Optional[Rect]:
    """``box`` extended along the stack axis to hold ``res`` when the text fits its width,
    overflows by at most ``slack`` and the extension touches no other object; else None.

    >>> g = _PageGeom([], [], True, False)
    >>> g.rects = {'a': [0, 0, 50, 15.6], 'b': [0, 30, 50, 40]}; g.kind = {'a': 'block', 'b': 'block'}
    >>> r = LayoutResult(extent_main=40, extent_stack=16.9)
    >>> _grow_into_free_space(g, 'a', g.rects['a'], r, False, set(), 2.0)
    [0, 0, 50, 16.9]
    >>> g.rects['b'] = [0, 16, 50, 26]
    >>> _grow_into_free_space(g, 'a', g.rects['a'], r, False, set(), 2.0) is None
    True
    """
    t = _T(box, vertical)
    if res.broken_word or res.extent_main > t[2] - t[0] + EPS or res.extent_stack > t[3] - t[1] + slack:
        return None
    grown = _T([t[0], t[1], t[2], t[1] + res.extent_stack], vertical)
    extra = _T([t[0], t[3], t[2], t[1] + res.extent_stack], vertical)
    for k, r in geom.rects.items():
        if k != bid and k not in exclude and k not in geom.children.get(bid, []) \
                and intersection_area(extra, r) > EPS:
            return None
    return grown


def fit_block(blk: PdfTextBlock, geom: _PageGeom, opts: FitOptions) -> str:
    """Return 'fitted' or 'reverted'. Mutates ``geom`` and ``blk`` spacing on success."""
    vertical = blk.direction == 'v'
    font_path = block_font_path(blk, opts.default_font_path)
    snap = geom.snapshot()
    spacing0 = blk.letter_spacing if vertical else blk.line_spacing
    exclude = _containers(geom, blk.id)

    def lay(box, spacing) -> LayoutResult:
        if vertical:
            return layout_for_block(blk, opts.default_font_path, box, letter_spacing=spacing)
        return layout_for_block(blk, opts.default_font_path, box, line_spacing=spacing)

    box = geom.rects[blk.id]
    orig_box = list(box)
    res = lay(box, spacing0)
    if res.fits(box):
        return 'fitted'
    # (0) wrapped text a little taller than the box (OCR boxes are tight on the ink, the font's
    # line box is not): let it run into free space below instead of widening across the art
    grown = _grow_into_free_space(geom, blk.id, box, res, vertical, exclude, 0.25 * blk.font_size)
    if grown is not None:
        geom.rects[blk.id] = grown
        return 'fitted'

    def tighten(b: Rect, res: LayoutResult) -> Rect:
        """Keep only the width actually used (never narrower than the original box)."""
        t, o = _T(b, vertical), _T(orig_box, vertical)
        # + a hair: a box exactly as wide as the line re-wraps on float noise when rendered
        need = max(o[2] - o[0], res.extent_main + 0.05)
        if t[2] - t[0] <= need + EPS:
            return b
        align = 'left' if vertical else blk.align
        if align == 'right':
            t[0] = t[2] - need
        elif align == 'center':
            c = (o[0] + o[2]) / 2
            t[0], t[2] = max(t[0], c - need / 2), min(t[2], c + need / 2)
            if t[2] - t[0] < need - EPS:  # asymmetric room: keep the widened side
                t[0], t[2] = (t[2] - need, t[2]) if t[0] > _T(b, vertical)[0] else (t[0], t[0] + need)
        else:
            t[2] = t[0] + need
        return _T(t, vertical)

    # (1) widen
    box = _widen(geom, blk.id, blk.align, vertical, opts, exclude, gap=0.3 * blk.font_size)
    geom.rects[blk.id] = box
    res = lay(box, spacing0)
    if res.broken_word or res.extent_main > (box[3] - box[1] if vertical else box[2] - box[0]) + EPS:
        # a single word wider than the box: the gap is cosmetic, a word broken in two
        # ("hoặ / c") is not - widen up to the neighbour itself
        box = _widen(geom, blk.id, blk.align, vertical, opts, exclude)
        geom.rects[blk.id] = box
        res = lay(box, spacing0)
    if res.fits(box):
        geom.rects[blk.id] = tighten(box, res)
        return 'fitted'
    # (2) shrink spacing
    unit = min_line_spacing(font_path)
    min_spacing = (unit - 1.0) if vertical else unit
    spacing = spacing0
    while spacing - opts.step >= min_spacing - 1e-9:
        spacing = round(spacing - opts.step, 4)
        res = lay(box, spacing)
        if res.fits(box):
            _set_spacing(blk, vertical, spacing)
            geom.rects[blk.id] = tighten(box, res)
            return 'fitted'
    spacing = max(min(spacing0, spacing), min_spacing)
    # (3) grow + push chain
    res = lay(box, spacing)
    if res.broken_word or res.extent_main > (box[3] - box[1] if vertical else box[2] - box[0]) + EPS:
        geom.restore(snap)
        return 'reverted'  # a single word wider than the widened box cannot be fixed by pushing
    box = tighten(box, res)
    geom.rects[blk.id] = box
    t = _T(box, vertical)
    new_t = [t[0], t[1], t[2], t[1] + res.extent_stack]
    new_box = _T(new_t, vertical)
    before_push = geom.snapshot()
    ok = _push_chain(geom, blk.id, box, new_box, vertical, exclude, keep_gap=blk.font_size * max(spacing, 1.0))
    geom.rects[blk.id] = new_box
    if ok and _inside_page(geom, before_push, vertical, opts) and _T(new_box, vertical)[3] <= \
            max((opts.page_w if vertical else opts.page_h) - opts.margin, t[3]) + EPS:
        _set_spacing(blk, vertical, spacing)
        return 'fitted'
    # (4) revert everything this box changed
    geom.restore(snap)
    return 'reverted'


def _set_spacing(blk: PdfTextBlock, vertical: bool, value: float) -> None:
    if vertical:
        blk.letter_spacing = value
    else:
        blk.line_spacing = value


def _xform_page(blocks: List[PdfTextBlock], images: List[Dict], f) -> None:
    for b in blocks:
        b.xyxy = f(b.xyxy)
        if b.orig_xyxy:
            b.orig_xyxy = f(b.orig_xyxy)
        if b.fit_xyxy:
            b.fit_xyxy = f(b.fit_xyxy)
    for im in images:
        im['bbox'] = f(im['bbox'])
        if im.get('moved_to'):
            im['moved_to'] = f(im['moved_to'])


def fit_page(blocks: List[PdfTextBlock], images: List[Dict], opts: FitOptions,
             only_ids: Optional[set] = None) -> FitReport:
    """Fit every translated, unlocked block of one page (top->bottom, left->right).

    Blocks whose text is rotated (``angle`` != 0, e.g. on /Rotate pages) are fitted in their
    own frame — the page turned so that their text is horizontal — with every other object
    of the page as obstacles; geometry is mapped back afterwards (pdf/rotation.py).
    """
    angles = sorted({b.angle for b in blocks})
    if angles == [0] or not angles:
        return _fit_page_frame(blocks, images, opts, only_ids)
    from dataclasses import replace
    from pdftranslator.pdf.rotation import frame_size, from_frame, to_frame
    if opts.reset:  # what _PageGeom(reset=True) does, once for all frames
        for b in blocks:
            if not b.locked and (b.fit_state != 'manual' or opts.refit_manual) and b.orig_xyxy:
                b.xyxy = list(b.orig_xyxy)
        for im in images:
            im.pop('moved_to', None)
    W, H = opts.page_w, opts.page_h
    report = FitReport()
    for a in angles:
        ids = {b.id for b in blocks if b.angle == a}
        if only_ids is not None:
            ids &= set(only_ids)
        if not ids:
            continue
        fw, fh = frame_size(W, H, a)
        _xform_page(blocks, images, lambda r, a=a: to_frame(r, W, H, a))
        try:
            rep = _fit_page_frame(blocks, images, replace(opts, page_w=fw, page_h=fh, reset=False), ids)
        finally:
            _xform_page(blocks, images, lambda r, a=a: [round(v, 4) for v in from_frame(r, W, H, a)])
        for k in ('fitted', 'reverted', 'skipped', 'missing_glyph'):
            getattr(report, k).extend(getattr(rep, k))
    return report


def _fit_page_frame(blocks: List[PdfTextBlock], images: List[Dict], opts: FitOptions,
                    only_ids: Optional[set] = None) -> FitReport:
    report = FitReport()
    geom = _PageGeom(blocks, images, opts.reset, opts.refit_manual)
    order = sorted(blocks, key=lambda b: (round(geom.rects[b.id][1], 1), geom.rects[b.id][0]))
    for blk in order:
        if only_ids is not None and blk.id not in only_ids:
            continue
        if blk.locked or not blk.translation.strip() or (blk.fit_state == 'manual' and not opts.refit_manual):
            report.skipped.append(blk.id)
            continue
        try:
            font_path = block_font_path(blk, opts.default_font_path)
        except FontNotFound:
            raise
        missing = TextMeasure(font_path, blk.font_size).missing_glyphs(blk.translation)
        spacing_backup = (blk.line_spacing, blk.letter_spacing)
        state = fit_block(blk, geom, opts)
        if state == 'fitted':
            blk.fit_state = 'fitted'
            blk.caution = None
            report.fitted.append(blk.id)
        else:
            blk.line_spacing, blk.letter_spacing = spacing_backup
            blk.fit_state = 'reverted'
            blk.caution = {'code': 'fit_overflow', 'message': 'Bản dịch không vừa: đã giãn, thu line spacing, đẩy box nhưng tràn trang; đã hủy thay đổi.'}
            report.reverted.append(blk.id)
        if missing:
            blk.caution = {'code': 'font_missing_glyph', 'message': 'Font thiếu glyph: ' + ''.join(missing)}
            report.missing_glyph.append(blk.id)
    # write geometry back
    for b in blocks:
        r = geom.rects[b.id]
        if b.id in report.fitted or b.xyxy != r:
            b.xyxy = list(r)
        if b.id in report.fitted:
            b.fit_xyxy = list(r)
    for im in images:
        key = f"img:{im['xref']}:{im.get('occurrence', 0)}"
        r = geom.rects[key]
        if [round(v, 3) for v in r] != [round(v, 3) for v in im['bbox']]:
            im['moved_to'] = list(r)
        else:
            im.pop('moved_to', None)
    return report
