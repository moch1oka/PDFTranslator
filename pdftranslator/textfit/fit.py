"""Fit translations into their boxes (spec 2.5 / design doc 02 §9.2).

Per box, in order: (0) layout as is, letting it run a quarter of the font size into free space
below; (1) widen along the line direction according to the alignment - only as much as the
text needs to keep the box height, at most to the nearest obstacle (other boxes, images,
page margin); (2) shrink line spacing (vertical text: letter spacing) down to the "ỵ"/"Ổ"
minimum; (3) grow the box and push the obstacles below it (vertical: to the right) by
linear translation, chained; (4) if anything is pushed outside the page, revert every change
made for this box and mark it with a yellow caution. Font size is never reduced.

Labels on a figure (boxes inside an image) first try to keep their shape on the figure:
tighter line spacing at the original width, then the least widening that stays inside the
image, then more lines into free space of the image below the label. Only then the steps
above, which may leave the image.

Text in a closed speech bubble (``blk.bubble``, found at inpaint time) is first re-wrapped
inside the bubble; a translation too long for it at its font size gets a larger bubble drawn
over the old one (``blk.bubble['draw']``, rendered under the text) instead of running
across the outline.

Vertical text is handled by running the same code on transposed rectangles.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from pdftranslator.utils.textblock import PdfTextBlock, intersection_area

from .layout import LayoutResult, layout_block
from .metrics import FontNotFound, TextMeasure, resolve_font_path, variant_font_path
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


def block_font_for(blk: PdfTextBlock, default_font_path: str):
    """``style -> font file`` for inline-styled text of ``blk``: the block's own font for its
    own style, the bold / italic file of the same family for the rest."""
    base = block_font_path(blk, default_font_path)

    def font_for(st) -> str:
        b, i = blk.bold or st.bold, blk.italic or st.italic
        if (b, i) == (bool(blk.bold), bool(blk.italic)):
            return base
        return variant_font_path(resolve_font_path(blk.font_file, default_font_path, False, False), b, i)
    return font_for


def styled_spans(blk: PdfTextBlock):
    """Spans of a markdown translation that has inline styles, else None (plain layout)."""
    if blk.markup != 'md' or not blk.translation:
        return None
    from pdftranslator.utils.richtext import has_styles
    sp = blk.translation_spans()
    return sp if has_styles(sp) else None


def layout_for_block(blk: PdfTextBlock, default_font_path: str = '', box: Optional[Sequence[float]] = None,
                     line_spacing: Optional[float] = None, letter_spacing: Optional[float] = None) -> LayoutResult:
    spans = styled_spans(blk) if blk.direction == 'h' else None
    return layout_block(
        blk.plain_translation, box if box is not None else blk.xyxy,
        align=blk.align, size=blk.font_size,
        line_spacing=blk.line_spacing if line_spacing is None else line_spacing,
        letter_spacing=blk.letter_spacing if letter_spacing is None else letter_spacing,
        direction=blk.direction, font_path=block_font_path(blk, default_font_path),
        spans=spans, font_for=block_font_for(blk, default_font_path) if spans else None)


def _split_side_overlaps(blocks: List[PdfTextBlock], rects: Dict[str, Rect], fixed: set) -> None:
    """Two horizontal labels side by side whose OCR boxes overlap by a sliver ("Right upper"
    ends at 146, "Ascending" starts at 143): the sliver is cut at its middle, or a right-aligned
    translation runs into the next label's text.

    >>> a = PdfTextBlock([110, 154, 146, 167], font_size=7.4, translation='x', align='right')
    >>> b = PdfTextBlock([143, 154, 182, 167], font_size=7.4, translation='y')
    >>> r = {a.id: list(a.xyxy), b.id: list(b.xyxy)}
    >>> _split_side_overlaps([a, b], r, set()); r[a.id], r[b.id]
    ([110.0, 154.0, 143.02, 167.0], [145.98, 154.0, 182.0, 167.0])
    """
    hs = [b for b in blocks if b.direction == 'h' and not b.angle]
    for a in hs:
        for b in hs:
            if a is b:
                continue
            ra, rb = rects[a.id], rects[b.id]
            if not (ra[0] < rb[0] < ra[2] < rb[2]):
                continue  # b must start inside a and end past it
            ov, fs = ra[2] - rb[0], min(a.font_size, b.font_size)
            band = _overlap(ra[1], ra[3], rb[1], rb[3])
            if ov > 0.6 * fs or band < 0.5 * min(ra[3] - ra[1], rb[3] - rb[1]):
                continue
            mid, half = (ra[2] + rb[0]) / 2, 0.2 * fs   # ~ a word space between the two
            if a.id not in fixed:
                ra[2] = round(mid - half, 2)
            if b.id not in fixed:
                rb[0] = round(mid + half, 2)


class _PageGeom:
    """Mutable rectangles of every object on the page, keyed by id."""

    def __init__(self, blocks: List[PdfTextBlock], images: List[Dict], reset: bool, refit_manual: bool):
        self.rects: Dict[str, Rect] = {}
        self.kind: Dict[str, str] = {}
        self.fixed: set = set()
        self.one_line: Dict[str, bool] = {}   # one source line: a row the push chain keeps together
        # untranslated fill-in lines ("..........", "...... a woman's hat"): x where their dots end
        self.leader_end: Dict[str, float] = {}
        for b in blocks:
            self.one_line[b.id] = len(b.lines) <= 1
            src = ' '.join(b.text)
            lead = re.match(r'[\s.…_]*', src).group()
            if not b.translation.strip() and b.direction == 'h' and len(b.text) == 1 and lead.count('.') >= 3:
                x0_, x1_ = b.xyxy[0], b.xyxy[2]
                self.leader_end[b.id] = x1_ if len(lead) == len(src) else x0_ + (x1_ - x0_) * len(lead) / len(src)
            use_orig = reset and not b.locked and (b.fit_state != 'manual' or refit_manual)
            self.rects[b.id] = list(b.orig_xyxy if use_orig and b.orig_xyxy else b.xyxy)
            self.kind[b.id] = 'block'
            # locked, or PDF text that is not re-drawn (kept / untranslated): its glyphs stay
            # where they are, so moving its box would only hide an overlap
            if b.locked or not b.translation.strip():
                self.fixed.add(b.id)
        _split_side_overlaps(blocks, self.rects, self.fixed)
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
                # the rectangle being fitted, not b.xyxy: after a previous fit that may be a
                # widened box sticking out of the image
                br = self.rects[b.id]
                ba = max(1e-6, (br[2] - br[0]) * (br[3] - br[1]))
                if intersection_area(br, r) / ba >= 0.8 and ba < area:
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
    pushers: List[Tuple[Rect, Rect, str]] = [(_T(old, vertical), _T(new, vertical), bid)]
    moved_children, row_moved = set(), set()
    cands = [k for k in geom.rects if k != bid and k not in exclude]
    cands.sort(key=lambda k: (_T(geom.rects[k], vertical)[1], _T(geom.rects[k], vertical)[0]))
    start = {k: _T(geom.rects[k], vertical) for k in cands}
    for k in cands:
        if k in moved_children:
            continue
        t = start[k]                         # gaps are measured on the original layout
        cur = _T(geom.rects[k], vertical)    # moved already with its row
        need_top = None
        for o, n, who in pushers:
            if who == k or _overlap(n[0], n[2], t[0], t[2]) <= EPS:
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
        if need_top is None or need_top <= cur[1] + EPS:
            continue
        if k in geom.fixed:
            return False
        shift = need_top - cur[1]
        nt = [cur[0], cur[1] + shift, cur[2], cur[3] + shift]
        geom.rects[k] = _T(nt, vertical)
        pushers.append((t, nt, k))
        for child in geom.children.get(k, []):
            if child == bid:
                continue
            c = _T(geom.rects[child], vertical)
            geom.rects[child] = _T([c[0], c[1] + shift, c[2], c[3] + shift], vertical)
            moved_children.add(child)
        # a row moves as one: words of a word bank, the cells of a table row ("ném" and "viết"
        # stayed while the words under the pushed heading went down)
        if geom.kind[k] == 'block' and geom.one_line.get(k):
            h = t[3] - t[1]
            disp = nt[1] - t[1]
            for j in cands:
                if j == k or j in moved_children or j in geom.fixed or not geom.one_line.get(j) or j in row_moved:
                    continue
                s = start[j]
                c = _T(geom.rects[j], vertical)
                if abs(s[1] - t[1]) <= 0.25 * h and abs(s[3] - t[3]) <= 0.25 * h and \
                        _overlap(s[0], s[2], t[0], t[2]) <= EPS and s[1] + disp > c[1] + EPS:
                    ns = [s[0], s[1] + disp, s[2], s[3] + disp]
                    geom.rects[j] = _T(ns, vertical)
                    pushers.append((s, ns, j))
                    row_moved.add(j)
        row_moved.add(k)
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
                          exclude: set, slack: float, gap: float = 0.0) -> Optional[Rect]:
    """``box`` extended along the stack axis to hold ``res`` when the text fits its width,
    overflows by at most ``slack`` and the extension (plus ``gap``) touches no other object;
    else None.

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
    extra = _T([t[0], t[3], t[2], t[1] + res.extent_stack + gap], vertical)
    for k, r in geom.rects.items():
        if k != bid and k not in exclude and k not in geom.children.get(bid, []) \
                and intersection_area(extra, r) > EPS:
            return None
    return grown


def _place(lim: Rect, orig: Rect, need: float, align: str, vertical: bool) -> Rect:
    """A box ``need`` long along the line direction (never shorter than ``orig``), anchored on
    ``orig`` according to the alignment and kept inside ``lim`` (a widened ``orig``).

    >>> _place([0, 0, 100, 10], [20, 0, 40, 10], 30, 'left', False)
    [20, 0, 50, 10]
    >>> _place([0, 0, 100, 10], [20, 0, 40, 10], 30, 'right', False)
    [10, 0, 40, 10]
    >>> _place([25, 0, 100, 10], [30, 0, 40, 10], 30, 'center', False)
    [25, 0, 55, 10]
    """
    t, o = _T(lim, vertical), _T(orig, vertical)
    need = max(o[2] - o[0], need)
    if t[2] - t[0] <= need + EPS:
        return list(lim)
    if vertical:
        align = 'left'
    if align == 'right':
        t[2] = min(t[2], max(o[2], t[0] + need))
        t[0] = t[2] - need
    elif align == 'center':
        c = (o[0] + o[2]) / 2
        lo, hi = max(t[0], c - need / 2), min(t[2], c + need / 2)
        if hi - lo < need - EPS:  # asymmetric room: keep the widened side
            lo, hi = (t[2] - need, t[2]) if lo > t[0] else (t[0], t[0] + need)
        t[0], t[2] = lo, hi
    else:
        t[0] = max(t[0], min(o[0], t[2] - need))
        t[2] = t[0] + need
    return _T(t, vertical)


def _parent_image(geom: _PageGeom, bid: str, exclude: set) -> Optional[Rect]:
    """Rectangle of the image this block is a label of (it lies inside it), else None. The
    smallest such image: a scan with handwritten notes has a page-sized overlay image too,
    and a label "on" that would be free to grow across the whole page.

    >>> g = _PageGeom([], [], True, False)
    >>> g.rects = {'a': [10, 10, 20, 15], 'img:1:0': [0, 0, 600, 800], 'img:2:0': [5, 5, 100, 100]}
    >>> g.children = {'img:1:0': ['a'], 'img:2:0': ['a']}
    >>> _parent_image(g, 'a', {'img:1:0', 'img:2:0'})
    [5, 5, 100, 100]
    """
    cands = [geom.rects[k] for k in exclude if bid in geom.children.get(k, [])]
    return min(cands, key=lambda r: (r[2] - r[0]) * (r[3] - r[1])) if cands else None


_LEADER = re.compile(r'\.{6,}')
LEADER_SCALES = (0.8, 0.65, 0.5, 0.35)


def shrink_leaders(text: str, scale: float, floor: int = 8) -> str:
    """Shorten every dotted fill-in blank to ``scale`` of its length (at least ``floor`` dots).

    >>> shrink_leaders('Cô ấy ' + '.' * 40 + ' bữa trưa ... rồi', 0.5)
    'Cô ấy .................... bữa trưa ... rồi'
    >>> shrink_leaders('a ' + '.' * 10 + ' b', 0.35)
    'a ........ b'
    """
    return _LEADER.sub(lambda m: '.' * max(min(floor, len(m.group(0))), round(len(m.group(0)) * scale)), text)


def _free_of(geom: _PageGeom, bid: str, r: Rect, exclude: set) -> bool:
    return all(k == bid or k in exclude or geom.kind[k] != 'block' or intersection_area(r, v) <= EPS
               for k, v in geom.rects.items())


def _least_width(lay, spacing: float, lo: float, hi: float, max_h: float) -> Optional[Tuple[float, LayoutResult]]:
    """Least box width in [lo, hi] whose layout is at most ``max_h`` tall (no broken word)."""
    def ok(w):
        r = lay([0, 0, w, max(max_h, 1.0)], spacing)
        return r if not r.broken_word and r.extent_main <= w + EPS and r.extent_stack <= max_h + EPS else None
    if hi <= 0 or ok(hi) is None:
        return None
    lo = min(lo, hi)
    if ok(lo) is not None:
        return lo, ok(lo)
    while hi - lo > 0.25:
        mid = (lo + hi) / 2
        if ok(mid) is not None:
            hi = mid
        else:
            lo = mid
    return hi, ok(hi)


def _fit_bubble(blk: PdfTextBlock, geom: _PageGeom, opts: FitOptions, exclude: set, lay, spacing0: float,
                shrink_steps: List[float]) -> Optional[Tuple[Rect, float]]:
    """(text box, line spacing) for a block in a speech bubble: inside one of the bubble's
    usable rectangles, or - when the translation is too long for the bubble at its font size
    - centred in a larger bubble drawn over the old one (``blk.bubble['draw']``), the shape
    with the least area that stays on the image and off other text. None: neither works."""
    bub, fs = blk.bubble, blk.font_size
    orig = geom.rects[blk.id]
    ocx, ocy = (orig[0] + orig[2]) / 2, (orig[1] + orig[3]) / 2
    slack = 0.15 * fs
    for sp in [spacing0] + shrink_steps[:2]:
        for u in bub['rects']:
            uw, uh = u[2] - u[0], u[3] - u[1]
            got = _least_width(lay, sp, min(uw, orig[2] - orig[0]), uw, uh + slack)
            if got is None:
                continue
            w, res = got
            box = _place(u, orig, min(uw, res.extent_main + 0.05), blk.align, False)
            h = res.extent_stack
            top = min(max(ocy - h / 2, u[1]), u[3] - h) if h <= uh else u[1] - (h - uh) / 2
            box = [box[0], top, box[2], top + h]
            if _free_of(geom, blk.id, box, exclude):
                return box, sp
    # a larger bubble: only for a rounded outline (a square frame may be a table cell)
    B = bub['box']
    bw, bh = B[2] - B[0], B[3] - B[1]
    if not bub.get('round', min(bub.get('radius') or [0, 0]) >= 0.15 * min(bw, bh)):
        return None
    u0, ut = bub['rects'][0], bub['rects'][-1]
    pad_x = max(min(u0[0] - B[0], B[2] - u0[2]), 0.3 * fs)
    pad_y = max(min(ut[1] - B[1], B[3] - ut[3]), 0.2 * fs)
    parent = _parent_image(geom, blk.id, exclude)
    area = parent or [opts.margin, opts.margin, opts.page_w - opts.margin, opts.page_h - opts.margin]
    sw = float(bub.get('stroke_w') or 1.0)
    best = None
    full = lay([0, 0, 1e5, 1e5], spacing0)
    for n in range(1, 6):
        w_need = full.extent_main / n
        got = _least_width(lay, spacing0, max(1.0, w_need * 0.9), max(full.extent_main + 0.1, 1.0),
                           n * spacing0 * fs + fs)
        if got is None:
            continue
        w, res = got
        nw, nh = max(bw, res.extent_main + 2 * pad_x), max(bh, res.extent_stack + 2 * pad_y)
        cx, cy = (B[0] + B[2]) / 2, (B[1] + B[3]) / 2
        nb = [cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2]
        dx = max(0.0, area[0] - nb[0]) - max(0.0, nb[2] - area[2])
        dy = max(0.0, area[1] - nb[1]) - max(0.0, nb[3] - area[3])
        nb = [nb[0] + dx, nb[1] + dy, nb[2] + dx, nb[3] + dy]
        g = sw + 1.0   # the old outline lies outside the interior box: cover it
        nb = [min(nb[0], B[0] - g), min(nb[1], B[1] - g), max(nb[2], B[2] + g), max(nb[3], B[3] + g)]
        if nb[0] < area[0] - EPS - g or nb[2] > area[2] + EPS + g or nb[1] < area[1] - EPS - g or nb[3] > area[3] + EPS + g:
            continue
        tw, th = res.extent_main + 0.05, res.extent_stack
        mx, my = (nb[0] + nb[2]) / 2, (nb[1] + nb[3]) / 2
        box = [mx - tw / 2, my - th / 2, mx + tw / 2, my + th / 2]
        # other text may already touch the old bubble (two bubbles drawn overlapping): only
        # more overlap than that counts
        old = [B[0] - g, B[1] - g, B[2] + g, B[3] + g]
        if any(k != blk.id and k not in exclude and geom.kind[k] == 'block'
               and intersection_area(nb, v) > intersection_area(old, v) + EPS
               for k, v in geom.rects.items()) or not _free_of(geom, blk.id, box, exclude):
            continue
        a = (nb[2] - nb[0]) * (nb[3] - nb[1])
        if best is None or a < best[0] - EPS:
            best = (a, box, nb)
    if best is None:
        return None
    bub['draw'] = [round(v, 2) for v in best[2]]
    return best[1], spacing0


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

    if blk.bubble:
        blk.bubble.pop('draw', None)
        # an OCR box reaching over the outline (its ">" was the outline): the text goes
        # inside the bubble
        us = blk.bubble.get('rects') or []
        if us and not vertical and blk.angle == 0:
            b0 = geom.rects[blk.id]
            lo_, hi_ = min(u[0] for u in us), max(u[2] for u in us)
            if b0[0] < lo_ - EPS or b0[2] > hi_ + EPS:
                geom.rects[blk.id] = [max(b0[0], lo_), b0[1], max(max(b0[0], lo_) + 1.0, min(b0[2], hi_)), b0[3]]
    box = geom.rects[blk.id]
    orig_box = list(box)
    res = lay(box, spacing0)
    if res.fits(box):
        return 'fitted'
    gap = 0.3 * blk.font_size
    slack = 0.25 * blk.font_size
    if not vertical:
        # an OCR box hugs the ink, shorter than the font's line box: as many lines as the
        # original had are not an overflow (else a one-line label too short for one line of
        # Times wraps into two down the art - "Unit" -> "Đơn" over "vị")
        m = TextMeasure(font_path, blk.font_size)
        n_src = max(1, len(blk.lines))
        own = (m.ascender - m.descender) + (n_src - 1) * spacing0 * blk.font_size
        slack += max(0.0, own - (box[3] - box[1]))
    # (-) a fill-in blank "......" is elastic: the OCR layer's dot count says little about the
    # blank's width, and a translation around it is longer - shorten it before moving anything
    if _LEADER.search(blk.translation):
        text0 = blk.translation
        for sc in LEADER_SCALES:
            blk.translation = shrink_leaders(text0, sc)
            r = lay(box, spacing0)
            if r.fits(box) or _grow_into_free_space(geom, blk.id, box, r, vertical, exclude, slack) is not None:
                break
        res = lay(box, spacing0)
        if res.fits(box):
            return 'fitted'
    unit = min_line_spacing(font_path)
    min_spacing = (unit - 1.0) if vertical else unit
    shrink_steps = []
    s = spacing0
    while s - opts.step >= min_spacing - 1e-9:
        s = round(s - opts.step, 4)
        shrink_steps.append(s)

    # (b0) text in a speech bubble: re-wrapped inside the bubble, else the bubble is drawn
    # larger around it - never across the outline
    if blk.bubble and not vertical and blk.angle == 0 and blk.bubble.get('rects'):
        r = _fit_bubble(blk, geom, opts, exclude, lay, spacing0, shrink_steps)
        if r is not None:
            geom.rects[blk.id] = r[0]
            if r[1] != spacing0:
                _set_spacing(blk, vertical, r[1])
            return 'fitted'

    # (0) wrapped text a little taller than the box (OCR boxes are tight on the ink, the font's
    # line box is not): let it run into free space below instead of widening across the art
    grown = _grow_into_free_space(geom, blk.id, box, res, vertical, exclude, slack)
    if grown is not None:
        geom.rects[blk.id] = grown
        return 'fitted'

    def main_len(b: Rect) -> float:
        t = _T(b, vertical)
        return t[2] - t[0]

    def tighten(b: Rect, res: LayoutResult) -> Rect:
        """Keep only the width actually used (never narrower than the original box).
        + a hair: a box exactly as wide as the line re-wraps on float noise when rendered."""
        return _place(b, orig_box, res.extent_main + 0.05, blk.align, vertical)

    def accept(b: Rect, spacing: float, slack_: float, gap_: float = 0.0, floor: Optional[float] = None):
        """``b`` (or ``b`` grown into free space below) when the text fits it, else None."""
        r = lay(b, spacing)
        if r.fits(b):
            return b
        g = _grow_into_free_space(geom, blk.id, b, r, vertical, exclude, slack_, gap_)
        if g is not None and floor is not None and _T(g, vertical)[3] > floor + EPS:
            return None
        return g

    def narrowest(lim: Rect, spacing: float, slack_: float) -> Optional[Rect]:
        """The least widening of the original box inside ``lim`` that holds the text, so a
        label keeps its shape instead of becoming one long line."""
        def tall_enough(b):
            r = lay(b, spacing)
            t = _T(b, vertical)
            return not r.broken_word and r.extent_main <= t[2] - t[0] + EPS and r.extent_stack <= t[3] - t[1] + slack_ + EPS
        # the width the text needs (layout only: obstacles below the full width of ``lim``
        # say nothing about a narrower box), then whether that box is free
        if not tall_enough(lim):
            return None
        lo, hi = main_len(orig_box), main_len(lim)
        while hi - lo > 0.25:
            mid = (lo + hi) / 2
            if tall_enough(_place(lim, orig_box, mid, blk.align, vertical)):
                hi = mid
            else:
                lo = mid
        best = accept(_place(lim, orig_box, hi, blk.align, vertical), spacing, slack_)
        if best is None and hi < main_len(lim) and accept(lim, spacing, slack_) is not None:
            # the wrapped shape has no free room below: the least width that needs none
            # (not the whole of ``lim``, which may span the page)
            lo, hi = hi, main_len(lim)
            while hi - lo > 0.25:
                mid = (lo + hi) / 2
                if accept(_place(lim, orig_box, mid, blk.align, vertical), spacing, slack_) is not None:
                    hi = mid
                else:
                    lo = mid
            best = accept(_place(lim, orig_box, hi, blk.align, vertical), spacing, slack_)
        return best

    def done(b: Rect, spacing: float) -> str:
        geom.rects[blk.id] = b
        if spacing != spacing0:
            _set_spacing(blk, vertical, spacing)
        return 'fitted'

    parent = _parent_image(geom, blk.id, exclude)
    if parent is not None:
        # a label on a figure: keep its shape and stay on the figure before anything else
        # (a) tighter line spacing at the original width
        for sp in shrink_steps:
            r = accept(orig_box, sp, slack)
            if r is not None:
                return done(r, sp)
        # (b) the least widening that stays on the figure
        lim = _T(_widen(geom, blk.id, blk.align, vertical, opts, exclude, gap=gap), vertical)
        p, o = _T(parent, vertical), _T(orig_box, vertical)
        lim[0], lim[2] = max(lim[0], min(p[0], o[0])), min(lim[2], max(p[2], o[2]))
        lim = _T(lim, vertical)
        for sp in [spacing0] + shrink_steps[-1:]:
            r = narrowest(lim, sp, slack)
            if r is not None:
                return done(r, sp)
        # (c) more lines at the original width, into free space of the figure below the label
        for sp in [spacing0] + shrink_steps[-1:]:
            r = accept(orig_box, sp, float('inf'), gap, floor=_T(parent, vertical)[3])
            if r is not None:
                return done(r, sp)

    # (1) widen
    box = _widen(geom, blk.id, blk.align, vertical, opts, exclude, gap=gap)
    geom.rects[blk.id] = box
    res = lay(box, spacing0)
    if res.broken_word or res.extent_main > main_len(box) + EPS:
        # a single word wider than the box: the gap is cosmetic, a word broken in two
        # ("hoặ / c") is not - widen up to the neighbour itself
        box = _widen(geom, blk.id, blk.align, vertical, opts, exclude)
        geom.rects[blk.id] = box
        res = lay(box, spacing0)
    if res.fits(box):
        # only as wide as needed to keep the box height: widening to the limit would turn
        # every overflowing label into one long line
        r = narrowest(box, spacing0, 0.0) or box
        geom.rects[blk.id] = tighten(r, lay(r, spacing0))
        return 'fitted'
    # (2) shrink spacing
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
    if res.broken_word or res.extent_main > main_len(box) + EPS:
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
    # (3b) nothing below may move (text kept as it is, a locked box): grow upwards into free
    # space instead, if there is enough above the box
    geom.restore(snap)
    top = t[3] - res.extent_stack
    if top >= opts.margin - EPS:
        up = _T([t[0], top, t[2], t[3]], vertical)
        extra = _T([t[0], top, t[2], t[1]], vertical)
        if all(k == blk.id or k in exclude or blk.id in geom.children.get(k, [])
               or intersection_area(extra, r) <= EPS for k, r in geom.rects.items()):
            geom.rects[blk.id] = up
            _set_spacing(blk, vertical, spacing)
            return 'fitted'
    # (3c) one line a little too long for the room before a fill-in line ("1 a hat for a woman
    # ......"): it runs on along the dotted line, as an answer is written on it, rather than
    # wrapping over the next item
    if not vertical and geom.one_line.get(blk.id) and '\n' not in blk.translation:
        w = TextMeasure(font_path, blk.font_size).width(blk.plain_translation) + 0.5
        o = orig_box
        cand = [o[0], o[1], o[0] + w, o[3]]
        # (OCR boxes of consecutive rows touch: a sliver is no hit)
        hits = [k for k, r in geom.rects.items() if k != blk.id and k not in exclude
                and blk.id not in geom.children.get(k, []) and intersection_area(cand, r) > EPS
                and _overlap(cand[1], cand[3], r[1], r[3]) > 0.25 * (cand[3] - cand[1])]
        if cand[2] <= opts.page_w - opts.margin and all(
                k in geom.leader_end and cand[2] <= geom.leader_end[k] - 0.3 * blk.font_size for k in hits):
            geom.rects[blk.id] = cand
            return 'fitted'
    # (4) revert everything this box changed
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


def _reflow_word_rows(blocks: List[PdfTextBlock], geom: _PageGeom, opts: FitOptions,
                      only_ids: Optional[set] = None) -> None:
    """A word bank ("fix  help  leave  meet  sell  work"): one block per word, side by side.
    A translation longer than its word ("sửa chữa" for "fix") wraps under it, across the
    exercise below, though the row has room: the row is laid out again left to right, each
    word at its place or just after the one before, within the row's span (plus one gap).

    >>> mk = lambda x0, x1, t: PdfTextBlock([x0, 100, x1, 118], font_size=13.5, translation=t, text=['w'])
    >>> bs = [mk(112, 132, 'sửa chữa'), mk(157, 189, 'giúp đỡ'), mk(213, 251, 'rời khỏi'), mk(276, 315, 'gặp')]
    >>> g = _PageGeom(bs, [], True, False)
    >>> _reflow_word_rows(bs, g, FitOptions(595, 842)); [round(g.rects[b.id][0]) for b in bs]
    [112, 179, 239, 301]
    """
    vertical_ok = lambda b: b.direction == 'h' and not b.angle and geom.one_line.get(b.id)
    cands = [b for b in blocks if vertical_ok(b) and not b.locked and b.translation.strip()
             and (b.fit_state != 'manual' or opts.refit_manual) and (only_ids is None or b.id in only_ids)
             and len(b.plain_translation.split()) <= 3 and len(' '.join(b.text).split()) <= 2
             and not _LEADER.search(b.translation)]
    used = set()
    for b in sorted(cands, key=lambda b: geom.rects[b.id][0]):
        if b.id in used:
            continue
        r0 = geom.rects[b.id]
        h = r0[3] - r0[1]
        row = [c for c in cands if c.id not in used and abs(geom.rects[c.id][1] - r0[1]) <= 0.25 * h
               and abs(geom.rects[c.id][3] - r0[3]) <= 0.25 * h and abs(c.font_size - b.font_size) <= 0.5]
        row.sort(key=lambda c: geom.rects[c.id][0])
        fs = b.font_size
        # consecutive words only: a gap wider than a few words, or anything between, ends the row
        runs, cur = [], [row[0]] if row else []
        ids = {c.id for c in row}
        for p, q in zip(row, row[1:]):
            rp, rq = geom.rects[p.id], geom.rects[q.id]
            between = any(k not in ids and _overlap(r[1], r[3], r0[1], r0[3]) > 0.3 * h
                          and _overlap(r[0], r[2], rp[2], rq[0]) > EPS
                          for k, r in geom.rects.items() if geom.kind[k] == 'block')
            if rq[0] - rp[2] > 4 * fs or between:
                runs.append(cur)
                cur = []
            cur.append(q)
        if cur:
            runs.append(cur)
        for run in runs:
            used.update(c.id for c in run)
            if len(run) < 3:
                continue
            rs = [geom.rects[c.id] for c in run]
            # the row of a table / of a two-row word bank: its columns line up with the row
            # above or below, and moving one row alone breaks them
            ids_run = {c.id for c in run}
            near = [r for k, r in geom.rects.items() if k not in ids_run and geom.kind[k] == 'block'
                    and 0 < abs(r[1] - rs[0][1]) <= 2.5 * h]
            if sum(any(abs(r[0] - q[0]) <= 2.0 for r in near) for q in rs[1:]) >= 2:
                continue
            ws = [TextMeasure(block_font_path(c, opts.default_font_path), c.font_size).width(c.plain_translation)
                  for c in run]
            if all(w <= r[2] - r[0] + EPS for w, r in zip(ws, rs)):
                continue
            gaps = [q[0] - p[2] for p, q in zip(rs, rs[1:])]
            g_min = max(0.6 * fs, min(gaps) * 0.5)
            limit = rs[-1][2] + sum(gaps) / len(gaps)
            # nothing else on the row to the right within that limit
            for k, r in geom.rects.items():
                if k not in {c.id for c in run} and geom.kind[k] == 'block' and \
                        _overlap(r[1], r[3], rs[0][1], rs[0][3]) > 0.3 * h and r[0] >= rs[-1][2] - EPS:
                    limit = min(limit, r[0] - 0.3 * fs)
            limit = min(limit, opts.page_w - opts.margin)
            # the span the words need (each at its place or just after the one before) ...
            end = None
            for w, r in zip(ws, rs):
                x = r[0] if end is None else max(r[0], end + g_min)
                end = x + max(w + 0.5, r[2] - r[0])
            total = sum(w + 0.5 for w in ws)
            span_end = min(limit, max(rs[-1][2], end))
            if rs[0][0] + total + g_min * (len(ws) - 1) > span_end + EPS:
                continue
            # ... with the words spread evenly over it, as a word bank is set
            step = (span_end - rs[0][0] - total) / (len(ws) - 1)
            xs, ends, x = [], [], rs[0][0]
            for w in ws:
                xs.append(x)
                ends.append(x + w + 0.5)
                x += w + 0.5 + step
            for c, x, e, r in zip(run, xs, ends, rs):
                geom.rects[c.id] = [round(x, 2), r[1], round(e, 2), r[3]]


def _fit_page_frame(blocks: List[PdfTextBlock], images: List[Dict], opts: FitOptions,
                    only_ids: Optional[set] = None) -> FitReport:
    report = FitReport()
    geom = _PageGeom(blocks, images, opts.reset, opts.refit_manual)
    _reflow_word_rows(blocks, geom, opts, only_ids)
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
        missing = TextMeasure(font_path, blk.font_size).missing_glyphs(blk.plain_translation)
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
