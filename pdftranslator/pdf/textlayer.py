"""Text-layer extraction shared by the ``pdftextlayer`` and ``mineru`` detectors (spec 5.2-5.3).

Visible text -> ``source='pdf_text'``; invisible text (render mode 3, span alpha == 0)
-> ``source='pdf_hidden'`` attached to the image it lies on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import List, Optional, Sequence, Tuple

import pymupdf as fitz

from pdftranslator.utils.textblock import LineInfo, PdfTextBlock, intersection_area, normalize_text

from .document import ImageInfo
from .rotation import angle_from_dir, from_frame, point_to_frame, to_frame


@dataclass
class RawLine:
    bbox: List[float]       # in the frame of ``angle`` (== page space when angle is 0)
    baseline: float         # frame y of the baseline ('v': x of the glyph origin)
    text: str
    size: float
    color: List[int]
    font: str
    bold: bool
    italic: bool
    hidden: bool
    direction: str  # 'h' | 'v' (CJK vertical writing, wmode 1)
    image_idx: Optional[int] = None
    used: bool = False
    angle: int = 0                      # text direction in page space (pdf/rotation.py)
    cbbox: Optional[List[float]] = None  # page-space bbox
    page_wh: Tuple[float, float] = (0.0, 0.0)
    bullet: bool = False                 # row started with a (dropped) bullet glyph

    def __post_init__(self):
        if self.cbbox is None:
            self.cbbox = list(self.bbox)

    # page-space centre (layout boxes and user rectangles are in page space)
    @property
    def cx(self) -> float: return (self.cbbox[0] + self.cbbox[2]) / 2
    @property
    def cy(self) -> float: return (self.cbbox[1] + self.cbbox[3]) / 2


def _int2rgb(c: int) -> List[int]:
    return [(c >> 16) & 255, (c >> 8) & 255, c & 255]


def extract_lines(page: fitz.Page, images: Sequence[ImageInfo] = ()) -> List[RawLine]:
    flags = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_MEDIABOX_CLIP
    d = page.get_text('dict', flags=flags)
    out: List[RawLine] = []
    ur = (page.rect * page.derotation_matrix).normalize()
    W, H = float(ur.width), float(ur.height)
    for b in d.get('blocks', []):
        if b.get('type') != 0:
            continue
        for ln in b.get('lines', []):
            dx, dy = ln.get('dir', (1, 0))
            angle = 0
            if int(ln.get('wmode', 0)) == 1 and abs(dx) < 1e-3:
                direction = 'v'
            else:
                a = angle_from_dir(dx, dy)
                if a is None:
                    continue  # skewed text is out of scope (spec: only straight h/v)
                direction, angle = 'h', a
            # split a line where visibility changes so each RawLine is homogeneous
            groups: List[List[dict]] = []
            for sp in ln.get('spans', []):
                if not sp.get('text', '').strip():
                    if groups:
                        groups[-1].append(sp)
                    continue
                hidden = sp.get('alpha', 255) == 0
                if groups and (groups[-1][0].get('alpha', 255) == 0) == hidden:
                    groups[-1].append(sp)
                else:
                    groups.append([sp])
            for spans in groups:
                text = normalize_text(''.join(s['text'] for s in spans)).strip()
                if not text:
                    continue
                main = max(spans, key=lambda s: len(s['text'].strip()))
                x0 = min(s['bbox'][0] for s in spans); y0 = min(s['bbox'][1] for s in spans)
                x1 = max(s['bbox'][2] for s in spans); y1 = max(s['bbox'][3] for s in spans)
                fl = int(main.get('flags', 0))
                cb = [x0, y0, x1, y1]
                ox, oy = main['origin']
                if direction == 'v':
                    base = float(ox)
                else:
                    base = float(point_to_frame(ox, oy, W, H, angle)[1])
                out.append(RawLine(
                    bbox=to_frame(cb, W, H, angle),
                    baseline=base,
                    text=text,
                    size=float(median(s['size'] for s in spans)),
                    color=_int2rgb(int(main.get('color', 0))),
                    font=str(main.get('font', '')),
                    bold=bool(fl & 16), italic=bool(fl & 2),
                    hidden=main.get('alpha', 255) == 0,
                    direction=direction, angle=angle, cbbox=cb, page_wh=(W, H),
                ))
    for rl in out:
        best, best_a = None, 0.0
        for i, im in enumerate(images):
            a = intersection_area(rl.cbbox, im.bbox)
            if a > best_a:
                best, best_a = i, a
        rl.image_idx = best
    return out


def _compatible(a: RawLine, b: RawLine) -> bool:
    if a.direction != b.direction or a.hidden != b.hidden or a.angle != b.angle:
        return False
    s = max(a.size, b.size)
    if abs(a.size - b.size) > 0.15 * s:
        return False
    if a.direction == 'h':
        gap = b.baseline - a.baseline
        if gap <= 0.3 * s or gap > 1.8 * s:
            return False
        ov = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
        return ov >= 0.3 * min(a.bbox[2] - a.bbox[0], b.bbox[2] - b.bbox[0])
    gap = abs(b.baseline - a.baseline)
    if gap <= 0.3 * s or gap > 1.8 * s:
        return False
    ov = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
    return ov >= 0.3 * min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])


def group_lines(lines: List[RawLine]) -> List[List[RawLine]]:
    """Heuristic paragraph grouping used when no layout (MinerU) is available."""
    pools = []
    for ang in sorted({l.angle for l in lines if l.direction == 'h'}):
        pools.append(sorted([l for l in lines if l.direction == 'h' and l.angle == ang],
                            key=lambda l: (l.baseline, l.bbox[0])))
    pools.append(sorted([l for l in lines if l.direction == 'v'], key=lambda l: (-l.bbox[0], l.bbox[1])))
    groups: List[List[RawLine]] = []
    for pool in pools:
        open_groups: List[List[RawLine]] = []
        for ln in pool:
            target = None
            for g in open_groups:
                if _compatible(g[-1], ln):
                    target = g
                    break
            if target is None:
                target = []
                open_groups.append(target)
                groups.append(target)
            target.append(ln)
    return groups


BULLET_GLYPHS = set('○●•◦□■▪▫◯‣⁃–')
OCR_BULLET_GLYPHS = set('0oOCcQ')  # how OCR layers read a drawn round bullet


def _is_bullet(first: RawLine, nxt: RawLine) -> bool:
    t = first.text.strip()
    if len(t) != 1:
        return False
    if t in BULLET_GLYPHS:
        return True
    # a letter look-alike only in an OCR layer, and only set apart from the text after it
    return first.hidden and t in OCR_BULLET_GLYPHS and nxt.bbox[0] - first.bbox[2] >= 0.4 * nxt.size


_NUM_ITEM = None


def mark_numbered(rows: List[RawLine]) -> List[RawLine]:
    """Rows that start a numbered list ("1 It was warm...", "2 The film...") are flagged
    ``bullet`` so ``split_at_bullets`` gives one block per item. Only rows whose numbers run
    1-by-1 (at least two of them) count: "35 years old" wrapped to a line start does not.

    >>> mk = lambda y, t: RawLine([0, y, 200, y + 10], y + 8, t, 10, [0, 0, 0], 'f', False, False, True, 'h')
    >>> rows = mark_numbered([mk(0, '1 It was warm, so I took off'), mk(12, 'my coat. (take)'), mk(24, '2 The film was'),
    ...                       mk(36, '3 I knew Sarah'), mk(48, '35 years old.')])
    >>> [[l.text for l in g] for g in split_at_bullets(rows)]
    [['1 It was warm, so I took off', 'my coat. (take)'], ['2 The film was'], ['3 I knew Sarah', '35 years old.']]
    """
    import re
    global _NUM_ITEM
    if _NUM_ITEM is None:
        _NUM_ITEM = re.compile(r'^\(?(\d{1,2})[.)]?\s+\S')
    nums = []
    for i, r in enumerate(rows):
        m = _NUM_ITEM.match(r.text.strip())
        if m:
            nums.append((i, int(m.group(1))))
    run = []
    for i, n in nums:
        if run and n == run[-1][1] + 1:
            run.append((i, n))
        elif not run or len(run) < 2:
            run = [(i, n)]
    if len(run) >= 2:
        for i, _ in run:
            rows[i].bullet = True
    return rows


def split_at_bullets(lines: List[RawLine]) -> List[List[RawLine]]:
    """A layout paragraph that swallowed a bulleted list -> one group per item."""
    out: List[List[RawLine]] = []
    for ln in lines:
        if not out or getattr(ln, 'bullet', False):
            out.append([])
        out[-1].append(ln)
    return out


def merge_rows(lines: List[RawLine]) -> List[RawLine]:
    """Join lines of one group that sit on the same row (OCR layers split a row at a bullet,
    a bold word or a wide gap). A lone bullet glyph at the start of a row with other text
    (a round bullet OCR'd as "0") is dropped - the drawn bullet stays in the image - and the
    row is flagged ``bullet`` (see ``split_at_bullets``).
    Returns lines sorted top-to-bottom, each row one RawLine.

    >>> mk = lambda x0, y0, x1, t, s=13: RawLine([x0, y0, x1, y0 + 14], y0 + 11, t, s, [0, 0, 0], 'f', False, False, True, 'h')
    >>> rows = merge_rows([mk(136, 323, 150, '0', 18), mk(163, 327, 316, 'I work in'), mk(317, 327, 400, 'a store.'),
    ...                    mk(136, 342, 150, '0', 18), mk(163, 346, 300, 'We invited them')])
    >>> [r.text for r in rows], measure_block(rows)['line_spacing']
    (['I work in a store.', 'We invited them'], 1.462)
    >>> [[l.text for l in g] for g in split_at_bullets(rows + [mk(163, 365, 250, 'to the party.')])]
    [['I work in a store.'], ['We invited them', 'to the party.']]
    """
    if len(lines) < 2 or lines[0].direction != 'h':
        return lines
    rows: List[List[RawLine]] = []
    for ln in sorted(lines, key=lambda l: ((l.bbox[1] + l.bbox[3]) / 2, l.bbox[0])):  # frame space
        h = ln.bbox[3] - ln.bbox[1]
        for row in rows:
            r0, r1 = min(l.bbox[1] for l in row), max(l.bbox[3] for l in row)
            rh = r1 - r0
            if min(r1, ln.bbox[3]) - max(r0, ln.bbox[1]) > 0.5 * min(h, rh):
                row.append(ln)
                break
        else:
            rows.append([ln])
    out: List[RawLine] = []
    for row in rows:
        row.sort(key=lambda l: l.bbox[0])
        bullet = len(row) > 1 and _is_bullet(row[0], row[1])
        if bullet:
            row[0].used = True
            row = row[1:]
        if len(row) == 1:
            row[0].bullet = bullet
            out.append(row[0])
            continue
        main = max(row, key=lambda l: len(l.text))
        for l in row:
            l.used = True
        out.append(RawLine(bullet=bullet,
            bbox=[min(l.bbox[0] for l in row), min(l.bbox[1] for l in row),
                  max(l.bbox[2] for l in row), max(l.bbox[3] for l in row)],
            baseline=main.baseline, text=' '.join(l.text for l in row),
            size=float(median(l.size for l in row)), color=main.color, font=main.font,
            bold=main.bold, italic=main.italic, hidden=main.hidden, direction=main.direction,
            angle=main.angle,
            cbbox=[min(l.cbbox[0] for l in row), min(l.cbbox[1] for l in row),
                   max(l.cbbox[2] for l in row), max(l.cbbox[3] for l in row)],
            page_wh=main.page_wh, image_idx=main.image_idx))
    out.sort(key=lambda l: (l.baseline, l.bbox[0]))
    return out


def measure_block(lines: List[RawLine], default_line_spacing: float = 1.15) -> dict:
    """Font size, color, line spacing (baseline pitch / size) and alignment for a group."""
    size = float(median(l.size for l in lines))
    direction = lines[0].direction
    res = {'font_size': size, 'direction': direction, 'line_spacing': default_line_spacing,
           'letter_spacing': 0.0, 'align': 'left'}
    if len(lines) >= 2:
        bases = [l.baseline for l in lines]
        diffs = [abs(b - a) for a, b in zip(bases, bases[1:])]
        ls = round(median(diffs) / size, 3) if size > 0 else default_line_spacing
        # below ~0.8 the "lines" overlap: not a real line pitch (same-row pieces, overprint)
        res['line_spacing'] = ls if ls >= 0.8 else default_line_spacing
    tol = 0.5 * size
    if direction == 'h' and len(lines) >= 2:
        x0s = [l.bbox[0] for l in lines]; x1s = [l.bbox[2] for l in lines]
        cxs = [l.cx for l in lines]
        body = lines[:-1]
        left = max(x0s) - min(x0s) <= tol
        right = max(x1s) - min(x1s) <= tol
        center = max(cxs) - min(cxs) <= tol
        body_right = len(body) >= 2 and max(l.bbox[2] for l in body) - min(l.bbox[2] for l in body) <= tol
        if left and body_right and not right:
            res['align'] = 'justify'
        elif left and right and len(lines) >= 3:
            res['align'] = 'justify'
        elif left:
            res['align'] = 'left'
        elif right:
            res['align'] = 'right'
        elif center:
            res['align'] = 'center'
    return res


def lines_to_block(lines: List[RawLine], images: Sequence[ImageInfo], page_idx: int, det_model: str,
                   default_line_spacing: float = 1.15) -> PdfTextBlock:
    m = measure_block(lines, default_line_spacing)
    x0 = min(l.bbox[0] for l in lines); y0 = min(l.bbox[1] for l in lines)
    x1 = max(l.bbox[2] for l in lines); y1 = max(l.bbox[3] for l in lines)
    hidden = lines[0].hidden
    img_ref = None
    idxs = [l.image_idx for l in lines if l.image_idx is not None]
    if idxs:
        im = images[max(set(idxs), key=idxs.count)]
        img_ref = {'page': page_idx, 'xref': im.xref, 'occurrence': im.occurrence}
    main = max(lines, key=lambda l: len(l.text))
    for l in lines:
        l.used = True
    # geometry was measured in the text's frame; store it in page space
    angle = lines[0].angle if len({l.angle for l in lines}) == 1 else 0
    W, H = lines[0].page_wh
    back = (lambda r: from_frame(r, W, H, angle)) if angle else (lambda r: list(r))
    return PdfTextBlock(
        xyxy=back([x0, y0, x1, y1]) if angle else [min(l.cbbox[0] for l in lines), min(l.cbbox[1] for l in lines),
                                                    max(l.cbbox[2] for l in lines), max(l.cbbox[3] for l in lines)],
        source='pdf_hidden' if hidden else 'pdf_text',
        det_model=det_model,
        lines=[LineInfo(bbox=list(l.cbbox), baseline=l.baseline, text=l.text) for l in lines],
        text=[l.text for l in lines],
        direction=m['direction'], angle=angle, align=m['align'], font_size=m['font_size'],
        line_spacing=m['line_spacing'], letter_spacing=m['letter_spacing'],
        color=list(main.color), bold=main.bold, italic=main.italic,
        image_ref=img_ref if hidden else None,
    )


def split_labels(group: List[RawLine], min_words: int = 1) -> List[List[RawLine]]:
    """Figure labels / table cells: every line is its own item unless it continues the line
    above: the line above ends with '-' or ',', or this one starts in lower case and the one
    above has at least ``min_words`` words (tables: 3, so a column of one-word cells
    "enjoyed / saw / went" stays apart while a wrapped sentence is kept whole).

    >>> mk = lambda y, t: RawLine([0, y, 60, y + 10], y + 8, t, 10, [0, 0, 0], 'f', False, False, True, 'h')
    >>> [[l.text for l in g] for g in split_labels([mk(0, 'ĐẠI CHI TRÊN'), mk(12, 'Xương đòn'), mk(24, 'Xương'),
    ...                                             mk(36, 'cánh tay'), mk(48, 'Upper-'), mk(60, 'Limb')])]
    [['ĐẠI CHI TRÊN'], ['Xương đòn'], ['Xương', 'cánh tay'], ['Upper-', 'Limb']]
    >>> [[l.text for l in g] for g in split_labels([mk(0, 'enjoyed'), mk(12, 'saw'), mk(24, 'It is said that she runs'),
    ...                                             mk(36, 'ten miles a day.')], min_words=3)]
    [['enjoyed'], ['saw'], ['It is said that she runs', 'ten miles a day.']]
    """
    out: List[List[RawLine]] = []
    for ln in group:
        t = ln.text.strip()
        prev = out[-1][-1].text.rstrip() if out else ''
        if out and (prev[-1:] in ('-', ',') or (t[:1].islower() and len(prev.split()) >= min_words)):
            out[-1].append(ln)
        else:
            out.append([ln])
    return out


TABLE_DPI = 150


def _rule_mask(ink, dpi: int, horizontal: bool):
    """Long thin runs of ink: table rules. Runs of >= ~9 pt are kept, scan breaks of a few px
    bridged, then only components >= ~22 pt long and at most ~2 pt thick survive (a word
    whose letters touch is long too, but as thick as the x-height).

    >>> import numpy as np
    >>> ink = np.zeros((60, 200), np.uint8); ink[10, 5:195] = 1; ink[10, 100:103] = 0   # broken rule
    >>> ink[30:42, 20:120] = 1                                                          # a "word"
    >>> m = _rule_mask(ink, 150, True); bool(m[10, 101]), bool(m[35, 50])
    (True, False)
    """
    import cv2
    import numpy as np
    L, L1, thick = int(0.3 * dpi), max(5, int(0.12 * dpi)), max(3, int(round(0.03 * dpi)))
    k = lambda n: cv2.getStructuringElement(cv2.MORPH_RECT, (n, 1) if horizontal else (1, n))  # noqa: E731
    m = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_OPEN, k(L1)), cv2.MORPH_CLOSE, k(7))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    length = st[:, cv2.CC_STAT_WIDTH] if horizontal else st[:, cv2.CC_STAT_HEIGHT]
    across = st[:, cv2.CC_STAT_HEIGHT] if horizontal else st[:, cv2.CC_STAT_WIDTH]
    # a skewed scan rule drifts a few px across its length: compare its mean thickness
    area = st[:, cv2.CC_STAT_AREA]
    good = (length >= L) & ((area / np.maximum(length, 1) <= thick) | (across <= thick))
    good[0] = False
    return good[lab]


def table_rules(page: fitz.Page, region, dpi: int = TABLE_DPI):
    """Ruling lines of a table region as two boolean masks (horizontal, vertical) in a
    raster of ``region`` at ``dpi``; None when the table is not ruled both ways (or the page
    is rotated: line boxes and the raster would not share axes)."""
    import cv2
    import numpy as np
    if int(page.rotation or 0) % 360:
        return None
    pix = page.get_pixmap(clip=fitz.Rect(region), dpi=dpi, colorspace=fitz.csGRAY)
    if pix.width < 20 or pix.height < 20:
        return None
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ink = (gray < 200).astype(np.uint8)  # scanned rules are thin and grey
    hm, vm = _rule_mask(ink, dpi, True), _rule_mask(ink, dpi, False)
    if not hm.any() or not vm.any():
        return None
    return hm, vm


def cell_groups(lines: List[RawLine], rules, region, dpi: int = TABLE_DPI) -> List[List[RawLine]]:
    """Lines of a ruled table grouped by cell: two lines are in one cell when they stack
    (or sit on one row) with no ruling line between them.

    >>> import numpy as np
    >>> hm = np.zeros((100, 200), bool); vm = np.zeros((100, 200), bool)
    >>> hm[50, :] = True; vm[:, 100] = True      # 2x2 grid at 72 dpi (1 px = 1 pt)
    >>> mk = lambda x0, y0, t: RawLine([x0, y0, x0 + 40, y0 + 10], y0 + 8, t, 10, [0, 0, 0], 'f', False, False, True, 'h')
    >>> ls = [mk(5, 5, 'Nhân lưng'), mk(5, 17, '(lateral'), mk(50, 17, 'dorsal)'), mk(5, 60, 'Gò'), mk(110, 5, 'Hồi')]
    >>> sorted(sorted(l.text for l in g) for g in cell_groups(ls, (hm, vm), [0, 0, 200, 100], 72))
    [['(lateral', 'Nhân lưng', 'dorsal)'], ['Gò'], ['Hồi']]
    """
    hm, vm = rules
    H, W = hm.shape
    k = dpi / 72.0

    def px(x, y):
        return int(round((x - region[0]) * k)), int(round((y - region[1]) * k))

    def h_sep(a, b):  # a above b
        x0, x1 = max(a.cbbox[0], b.cbbox[0]), min(a.cbbox[2], b.cbbox[2])
        (px0, py0), (px1, py1) = px(x0, a.cy), px(x1, b.cy)
        sub = hm[max(0, py0):min(H, py1 + 1), max(0, px0):min(W, px1)]
        return sub.size == 0 or (sub.mean(axis=1) >= 0.5).any()

    def v_sep(a, b):  # a left of b
        y0, y1 = max(a.cbbox[1], b.cbbox[1]), min(a.cbbox[3], b.cbbox[3])
        (px0, py0), (px1, py1) = px(a.cx, y0), px(b.cx, y1)
        sub = vm[max(0, py0):min(H, py1), max(0, px0):min(W, px1 + 1)]
        return sub.size == 0 or (sub.mean(axis=0) >= 0.5).any()

    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(lines):
        for j, b in enumerate(lines):
            if j <= i:
                continue
            xo = min(a.cbbox[2], b.cbbox[2]) - max(a.cbbox[0], b.cbbox[0])
            yo = min(a.cbbox[3], b.cbbox[3]) - max(a.cbbox[1], b.cbbox[1])
            hmin = min(a.cbbox[3] - a.cbbox[1], b.cbbox[3] - b.cbbox[1])
            if yo > 0.5 * hmin:
                up, lo = (a, b) if a.cx <= b.cx else (b, a)
                joined = not v_sep(up, lo)
            elif xo > 0:
                up, lo = (a, b) if a.cy <= b.cy else (b, a)
                joined = not h_sep(up, lo)
            else:
                joined = False
            if joined:
                parent[find(i)] = find(j)
    groups = {}
    for i, l in enumerate(lines):
        groups.setdefault(find(i), []).append(l)
    return list(groups.values())


def blocks_from_text_layer(page: fitz.Page, page_idx: int, images: Sequence[ImageInfo], det_model: str,
                           default_line_spacing: float = 1.15,
                           layout_boxes: Optional[List[List[float]]] = None,
                           figure_regions: Optional[List[List[float]]] = None,
                           table_regions: Optional[List[List[float]]] = None) -> List[PdfTextBlock]:
    """Build blocks; with ``layout_boxes`` (e.g. MinerU paragraphs) lines are assigned to the box
    containing their centre first. Lines in ``figure_regions`` (MinerU figures / tables) are
    labels, not paragraphs (``split_labels``); in ``table_regions`` every line is a cell.
    The rest is grouped heuristically."""
    lines = extract_lines(page, images)
    blocks: List[PdfTextBlock] = []
    if layout_boxes:
        for box in layout_boxes:
            members = [l for l in lines if not l.used and box[0] <= l.cx <= box[2] and box[1] <= l.cy <= box[3]]
            # a layout box may mix visible and hidden lines; split them
            for hidden in (False, True):
                part = [l for l in members if l.hidden == hidden]
                if part:
                    mixed = len(set((p.direction, p.angle) for p in part)) > 1
                    for g in group_lines(part) if mixed else [sorted(part, key=lambda l: (l.baseline, l.bbox[0]))]:
                        for item in split_at_bullets(mark_numbered(merge_rows(g))):
                            blocks.append(lines_to_block(item, images, page_idx, det_model, default_line_spacing))
    def _in(l, regions):
        return any(r[0] <= l.cx <= r[2] and r[1] <= l.cy <= r[3] for r in regions or [])

    # ruled tables: one block per cell, whatever its lines say ("Nhân lưng bên" + its
    # English gloss "(lateral dorsal nucleus - LD)" on the next lines is one cell)
    for reg in table_regions or []:
        cell_lines = [l for l in lines if not l.used and l.direction == 'h' and not l.angle
                      and reg[0] <= l.cx <= reg[2] and reg[1] <= l.cy <= reg[3]]
        rules = table_rules(page, reg) if cell_lines else None
        if rules is None:
            continue
        cells = cell_groups(cell_lines, rules, reg)
        for g in [[l for l in c if l.hidden == h] for c in cells for h in (False, True)]:
            for item in split_at_bullets(merge_rows(g)) if g else []:
                blk = lines_to_block(item, images, page_idx, det_model, default_line_spacing)
                blk.role = 'table_cell'
                blocks.append(blk)
    if figure_regions or table_regions:
        inside = [l for l in lines if not l.used and (_in(l, figure_regions) or _in(l, table_regions))]
        for g in group_lines(inside):
            for item in split_at_bullets(merge_rows(g)):
                if item and item[0].direction == 'h':
                    labels = split_labels(item, 3 if _in(item[0], table_regions) else 1)
                else:
                    labels = [item]
                in_table = bool(item) and _in(item[0], table_regions)
                for lab in labels:
                    blk = lines_to_block(lab, images, page_idx, det_model, default_line_spacing)
                    blk.role = 'table_cell' if in_table else 'figure_label'
                    blocks.append(blk)
    rest = [l for l in lines if not l.used]
    for g in group_lines(rest):
        for item in split_at_bullets(mark_numbered(merge_rows(g))):
            blocks.append(lines_to_block(item, images, page_idx, det_model, default_line_spacing))
    return blocks
