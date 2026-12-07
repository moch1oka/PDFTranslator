"""MinerU middle JSON -> per-page layout in PDF points.

Two schemas (see ``client.py``):

* MinerU <= 3.x ``middle.json``: ``pdf_info[i]`` with ``page_idx``, ``page_size`` [w, h],
  ``para_blocks`` (each ``type``, ``bbox``, ``lines[].spans[].content`` or nested ``blocks``).
  Bboxes are in the page's point space; they are rescaled when ``page_size`` differs from the
  PDF page and de-normalised when they look like 0-1 or 0-1000 fractions.
* MinerU >= 4.x ``middle_json.json`` (``schema: docvortex.middle``): ``pages[i].blocks`` with
  ``type``, ``bbox`` as 0-1 fractions of the page, ``content`` either inline spans
  (``[{type: text|equation_inline|code_inline|hyperlink, content}]``), a string, or child
  blocks (image/table/chart/code/list/index). Page sizes are in
  ``extensions.docvortex_layout.pages[].width_pt/height_pt``. No line-level boxes.

MinerU sees pages the way a viewer shows them (``/Rotate`` applied), so all boxes are in the
*displayed* page space. ``transforms[page_idx]`` maps a box to the project's canonical
(unrotated) space; ``pdf_page_sizes`` are the displayed sizes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

TEXT_TYPES = {'text', 'title', 'list', 'index', 'ref_text', 'phonetic', 'aside_text', 'page_footnote',
              'image_caption', 'table_caption', 'table_footnote', 'image_footnote', 'code_caption'}
IMAGE_TYPES = {'image', 'image_body', 'table', 'table_body', 'chart', 'chart_body'}
DISCARD_TEXT_TYPES = {'header', 'footer', 'page_number', 'page_header', 'page_footer'}

# docvortex (MinerU >= 4)
DV_TEXT_TYPES = {'text', 'ref_text', 'doc_title', 'paragraph_title', 'header', 'footer', 'aside_text',
                 'page_footnote', 'image_caption', 'image_footnote', 'table_caption', 'table_footnote',
                 'chart_caption', 'chart_footnote', 'code_caption', 'code_footnote', 'algorithm_body'}
DV_IMAGE_TYPES = {'image', 'image_body', 'table', 'table_body', 'chart', 'chart_body'}
DV_CONTAINER_TYPES = {'image', 'table', 'chart', 'code', 'list', 'index'}
TITLE_TYPES = {'title', 'doc_title', 'paragraph_title'}


@dataclass
class MinerULine:
    bbox: List[float]
    text: str


@dataclass
class MinerUTextBlock:
    type: str
    bbox: List[float]
    lines: List[MinerULine] = field(default_factory=list)
    raw_text: str = ''          # MinerU >= 4: whole-block text (no line boxes)
    angle: float = 0.0          # MinerU >= 4: text direction in degrees (0 = horizontal)

    @property
    def text(self) -> str:
        if self.lines:
            return ' '.join(l.text for l in self.lines if l.text)
        return self.raw_text

    @property
    def is_title(self) -> bool:
        return self.type in TITLE_TYPES


@dataclass
class MinerUPage:
    page_idx: int
    page_size: List[float]
    text_blocks: List[MinerUTextBlock] = field(default_factory=list)
    image_regions: List[List[float]] = field(default_factory=list)
    table_regions: List[List[float]] = field(default_factory=list)  # subset of image_regions


def _span_text(span: Dict) -> str:
    if span.get('type') in ('image', 'table'):
        return ''
    t = span.get('content')
    if t is None:
        t = span.get('text', '')
    return str(t or '')


def _scale_fn(src_size: Sequence[float], dst_size: Optional[Sequence[float]], all_boxes: List[Sequence[float]]):
    sw, sh = (float(src_size[0]), float(src_size[1])) if src_size and len(src_size) >= 2 else (0.0, 0.0)
    dw, dh = (float(dst_size[0]), float(dst_size[1])) if dst_size else (sw, sh)
    mx = max((max(b[2], b[3]) for b in all_boxes if len(b) == 4), default=0.0)
    if all_boxes and mx <= 1.0 + 1e-6:
        fx, fy = dw, dh                      # 0-1 fractions
    elif sw and sh and dw and dh:
        fx, fy = dw / sw, dh / sh            # page_size differs from the PDF page (rendered scale)
    elif dst_size and all_boxes and mx <= 1000:
        fx, fy = dw / 1000.0, dh / 1000.0    # no page_size: 0-1000 grid (content_list style)
    else:
        fx = fy = 1.0
    return lambda b: [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]


def _walk(blocks: List[Dict], out_text: List, out_img: List, depth: int = 0, out_tab: Optional[List] = None) -> None:
    for blk in blocks or []:
        typ = str(blk.get('type', '')).lower()
        bbox = blk.get('bbox')
        if typ in IMAGE_TYPES and bbox and len(bbox) == 4:
            out_img.append(list(map(float, bbox)))
            if typ.startswith('table') and out_tab is not None:
                out_tab.append(list(map(float, bbox)))
        if blk.get('blocks') and depth < 4:   # image/table groups contain body + captions
            _walk(blk['blocks'], out_text, out_img, depth + 1, out_tab)
            continue
        if typ in TEXT_TYPES and bbox and len(bbox) == 4:
            lines = []
            for ln in blk.get('lines') or []:
                lb = ln.get('bbox') or bbox
                t = ''.join(_span_text(s) for s in ln.get('spans') or []).strip()
                lines.append(MinerULine(list(map(float, lb)), t))
            out_text.append(MinerUTextBlock(typ, list(map(float, bbox)), lines))


# ---- docvortex ------------------------------------------------------------------------
def inline_text(content) -> str:
    """Inline spans / string -> plain text (NBSP -> space)."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content.replace(' ', ' ')
    out = []
    for sp in content if isinstance(content, list) else [content]:
        if isinstance(sp, str):
            out.append(sp)
        elif isinstance(sp, dict):
            c = sp.get('content')
            if isinstance(c, list):
                out.append(inline_text(c))
            elif c is not None:
                t = str(c)
                out.append(f'${t}$' if sp.get('type') == 'equation_inline' else t)
    return ''.join(out).replace(' ', ' ')


def _is_block(x) -> bool:
    return isinstance(x, dict) and 'type' in x and ('bbox' in x or isinstance(x.get('content'), list)
                                                     and any(isinstance(c, dict) and 'bbox' in c for c in x['content']))


def _walk_dv(blocks: List[Dict], out_text: List, out_img: List, depth: int = 0,
             out_tab: Optional[List] = None) -> None:
    for blk in blocks or []:
        if not isinstance(blk, dict):
            continue
        typ = str(blk.get('type', '')).lower()
        bbox = blk.get('bbox')
        has_box = isinstance(bbox, (list, tuple)) and len(bbox) == 4
        if typ in DV_IMAGE_TYPES and has_box:
            out_img.append(list(map(float, bbox)))
            if typ.startswith('table') and out_tab is not None:
                out_tab.append(list(map(float, bbox)))
        content = blk.get('content')
        if typ in DV_CONTAINER_TYPES and isinstance(content, list) and depth < 6:
            kids = [c for c in content if _is_block(c)]
            if kids and all(isinstance(c.get('bbox'), (list, tuple)) for c in kids):
                _walk_dv(kids, out_text, out_img, depth + 1, out_tab)
                continue
            if typ in ('list', 'index') and has_box:   # children without boxes: one block for the list
                txt = '\n'.join(inline_text(c.get('content')) for c in kids) if kids else inline_text(content)
                if txt.strip():
                    out_text.append(MinerUTextBlock(typ, list(map(float, bbox)), raw_text=txt.strip()))
            continue
        if typ in DV_TEXT_TYPES and has_box:
            txt = inline_text(content).strip()
            out_text.append(MinerUTextBlock(typ, list(map(float, bbox)), raw_text=txt,
                                            angle=float(blk.get('angle') or 0)))


def _dv_sizes(middle: Dict) -> Dict[int, List[float]]:
    lay = ((middle.get('extensions') or {}).get('docvortex_layout') or {}).get('pages') or []
    out = {}
    for k, p in enumerate(lay):
        if isinstance(p, dict) and p.get('width_pt') and p.get('height_pt'):
            out[int(p.get('page_idx', k))] = [float(p['width_pt']), float(p['height_pt'])]
    return out


def _dedup(regions: List[List[float]]) -> List[List[float]]:
    uniq: List[List[float]] = []
    for r in regions:
        if not any(all(abs(a - b) < 0.5 for a, b in zip(r, u)) for u in uniq):
            uniq.append(r)
    return uniq


def is_docvortex(middle: Dict) -> bool:
    return isinstance(middle, dict) and 'pages' in middle and 'pdf_info' not in middle


def parse_middle(middle: Dict, pdf_page_sizes: Optional[Dict[int, Sequence[float]]] = None,
                 transforms: Optional[Dict[int, Callable[[List[float]], List[float]]]] = None) -> Dict[int, MinerUPage]:
    """
    >>> mid = {'pdf_info': [{'page_idx': 0, 'page_size': [100, 200], 'para_blocks': [
    ...     {'type': 'text', 'bbox': [10, 10, 90, 30], 'lines': [{'bbox': [10, 10, 90, 20],
    ...      'spans': [{'type': 'text', 'content': 'Hello'}]}]},
    ...     {'type': 'image', 'bbox': [0, 50, 100, 150], 'blocks': [{'type': 'image_body', 'bbox': [0, 50, 100, 150]}]}]}]}
    >>> p = parse_middle(mid)[0]
    >>> p.text_blocks[0].text, p.image_regions
    ('Hello', [[0.0, 50.0, 100.0, 150.0]])
    >>> dv = {'schema': 'docvortex.middle', 'pages': [{'page_idx': 0, 'blocks': [
    ...     {'type': 'paragraph_title', 'bbox': [0.1, 0.1, 0.5, 0.2], 'level': 2,
    ...      'content': [{'type': 'text', 'content': 'Intro duction'}]},
    ...     {'type': 'image', 'bbox': [0.0, 0.5, 1.0, 0.75], 'content': [
    ...         {'type': 'image_body', 'bbox': [0.0, 0.5, 1.0, 0.75], 'content': '', 'image_path': 'images/a.jpg'},
    ...         {'type': 'image_caption', 'bbox': [0.2, 0.8, 0.8, 0.85], 'content': [{'type': 'text', 'content': 'Cap'}]}]}]}],
    ...     'extensions': {'docvortex_layout': {'pages': [{'page_idx': 0, 'width_pt': 100, 'height_pt': 200}]}}}
    >>> p = parse_middle(dv)[0]
    >>> [(b.type, b.text, b.bbox) for b in p.text_blocks]
    [('paragraph_title', 'Intro duction', [10.0, 20.0, 50.0, 40.0]), ('image_caption', 'Cap', [20.0, 160.0, 80.0, 170.0])]
    >>> p.image_regions
    [[0.0, 100.0, 100.0, 150.0]]
    """
    pages: Dict[int, MinerUPage] = {}
    sizes = pdf_page_sizes or {}
    transforms = transforms or {}
    if is_docvortex(middle):
        dv_sizes = _dv_sizes(middle)
        for k, pg in enumerate(middle.get('pages') or []):
            idx = int(pg.get('page_idx', k))
            texts: List[MinerUTextBlock] = []
            imgs: List[List[float]] = []
            tabs: List[List[float]] = []
            _walk_dv(pg.get('blocks') or [], texts, imgs, 0, tabs)
            w, h = sizes.get(idx) or dv_sizes.get(idx) or (1.0, 1.0)
            tf = transforms.get(idx)

            def conv(b, w=float(w), h=float(h), tf=tf):
                r = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
                return tf(r) if tf else r
            for b in texts:
                b.bbox = conv(b.bbox)
            pages[idx] = MinerUPage(idx, [float(w), float(h)], texts, _dedup([conv(r) for r in imgs]),
                                    _dedup([conv(r) for r in tabs]))
        return pages
    for k, info in enumerate(middle.get('pdf_info') or []):
        idx = int(info.get('page_idx', k))
        size = list(info.get('page_size') or [])
        texts = []
        imgs = []
        tabs = []
        _walk(info.get('para_blocks') or info.get('preproc_blocks') or [], texts, imgs, 0, tabs)
        boxes = [b.bbox for b in texts] + imgs + [l.bbox for b in texts for l in b.lines]
        dst = sizes.get(idx)
        scale = _scale_fn(size, dst, boxes)
        tf = transforms.get(idx)
        conv = (lambda b, s=scale, t=tf: t(s(b))) if tf else scale
        for b in texts:
            b.bbox = conv(b.bbox)
            for l in b.lines:
                l.bbox = conv(l.bbox)
        pages[idx] = MinerUPage(idx, list(dst) if dst else size, texts, _dedup([conv(b) for b in imgs]),
                                _dedup([conv(b) for b in tabs]))
    return pages
