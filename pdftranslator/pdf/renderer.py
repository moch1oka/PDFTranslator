"""Write the translated PDF (spec 2.6, design doc 02 §10).

Always starts from the original file. Per page:
1. redact original text of translated ``pdf_text`` / ``pdf_hidden`` blocks (line boxes,
   images and vector art untouched);
2. images: put inpainted versions in place (``replace_image`` when the xref is used once,
   otherwise delete+insert at this placement); move images pushed by the fit step;
3. insert the translation as vector text with the embedded font (TextWriter);
then subset fonts and save.
"""
from __future__ import annotations

import os
import os.path as osp
from typing import Callable, Dict, Iterable, List, Optional

import pymupdf as fitz

from pdftranslator.pdf.document import image_infos, unrotated_pixmap, unrotated_rect
from pdftranslator.pdf.rotation import angle_from_vector, point_from_frame, to_frame
from pdftranslator.textfit.fit import layout_for_block
from pdftranslator.textfit.metrics import FontCache
from pdftranslator.utils.logger import logger as LOGGER
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans
from pdftranslator.utils.textblock import PdfTextBlock

REDACT_SHRINK = 0.5


def _shrink(r, d=REDACT_SHRINK) -> fitz.Rect:
    rr = fitz.Rect(r)
    if rr.width > 2 * d and rr.height > 2 * d:
        rr = fitz.Rect(rr.x0 + d, rr.y0 + d, rr.x1 - d, rr.y1 - d)
    return rr


def _should_erase(blk: PdfTextBlock) -> bool:
    return blk.source in ('pdf_text', 'pdf_hidden') and bool(blk.translation.strip()) and not blk.keeps_original


def _image_rect_key(im: Dict) -> str:
    return f"{im['xref']}:{im.get('occurrence', 0)}"


def _image_rotation(im: Dict) -> int:
    """Direction of the placement's x axis (insert_image ``rotate`` uses the same convention)."""
    tr = im.get('transform')
    return angle_from_vector(tr[0], tr[1]) if tr else 0


def _place_image(page: fitz.Page, xref: int, rect: fitz.Rect, filename: Optional[str], doc: fitz.Document,
                 rotate: int = 0) -> None:
    if filename:
        page.insert_image(rect, filename=filename, keep_proportion=False, overlay=False, rotate=rotate)
    else:
        page.insert_image(rect, stream=doc.extract_image(xref)['image'], keep_proportion=False, overlay=False,
                          rotate=rotate)


def render_page(out: fitz.Document, proj: ProjPdfTrans, page_idx: int, default_font_path: str = '',
                xref_usage: Optional[Dict[int, int]] = None) -> Dict:
    page = out[page_idx]
    pdata = proj.page(page_idx)
    stats = {'text_blocks': 0, 'images_replaced': 0, 'images_moved': 0, 'caution': 0}

    # 1. redact original text
    any_redact = False
    for blk in pdata.blocks:
        if not _should_erase(blk):
            continue
        rects = [ln.bbox for ln in blk.lines] or [blk.orig_xyxy or blk.xyxy]
        for r in rects:
            page.add_redact_annot(_shrink(r))
            any_redact = True
    if any_redact:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)

    # 2. images
    work = proj.paths['work']
    for im in pdata.images:
        xref, occ = int(im['xref']), int(im.get('occurrence', 0))
        inp = im.get('inpainted')
        inp_path = osp.join(work, inp) if inp else None
        if inp_path and not osp.exists(inp_path):
            LOGGER.warning(f'Missing inpainted image {inp_path}, keeping original.')
            inp_path = None
        moved = im.get('moved_to')
        shared_xref = (xref_usage or {}).get(xref, 1) > 1
        if not inp_path and not moved:
            continue
        if inp_path and not moved and not shared_xref:
            page.replace_image(xref, filename=inp_path)
            stats['images_replaced'] += 1
            continue
        # placement-specific change: hide this placement, insert the new one
        try:
            page.delete_image(xref) if not shared_xref else _cover_placement(page, im)
        except Exception as e:
            LOGGER.warning(f'delete_image({xref}) failed: {e}; drawing over the original.')
            _cover_placement(page, im)
        rect = fitz.Rect(moved or im['bbox'])
        _place_image(page, xref, rect, inp_path, out, _image_rotation(im))
        stats['images_moved' if moved else 'images_replaced'] += 1

    # 3. translated text as vector text. TextWriter wants the page's own (rotated) rect but
    # takes positions in unrotated space; rotated text is laid out in its frame and turned
    # around the frame origin with ``morph`` (Matrix(a) gives PyMuPDF line dir == angle).
    W, H = (lambda r: (r.width, r.height))(unrotated_rect(page))
    # larger speech bubbles drawn for translations too long for the original one
    for blk in pdata.blocks:
        d = (blk.bubble or {}).get('draw')
        if not d or not blk.translation.strip() or blk.keeps_original:
            continue
        r = fitz.Rect(d)
        rad = blk.bubble.get('radius') or [0, 0]
        radius = (min(0.5, max(0.0, rad[0]) / max(1.0, r.width)), min(0.5, max(0.0, rad[1]) / max(1.0, r.height)))
        page.draw_rect(r, color=tuple(c / 255 for c in blk.bubble.get('stroke') or (0, 0, 0)),
                       fill=tuple(c / 255 for c in blk.bubble.get('fill') or (255, 255, 255)),
                       width=float(blk.bubble.get('stroke_w') or 1.0),
                       radius=radius if min(radius) > 0 else None, overlay=True)
    writers: Dict[tuple, fitz.TextWriter] = {}   # one per colour (TextWriter has one colour)
    decorations = []                               # (p0, p1, colour, width) underline / strike
    for blk in pdata.blocks:
        if not blk.translation.strip() or blk.keeps_original:
            continue
        a = blk.angle
        fbox = to_frame(blk.xyxy, W, H, a)
        res = layout_for_block(blk, default_font_path, box=fbox)
        base_color = tuple(c / 255 for c in blk.color)
        if a:
            px, py = point_from_frame(fbox[0], fbox[1], W, H, a)
            own: Dict[tuple, fitz.TextWriter] = {}
            to_page = lambda x, y: (fitz.Point(px + x - fbox[0], py + y - fbox[1]) - (px, py)) * fitz.Matrix(a) + (px, py)  # noqa: E731
            for run in res.runs:
                if not run.text:
                    continue
                color = _run_color(run, base_color)
                tw = own.get(color) or own.setdefault(color, fitz.TextWriter(page.rect))
                tw.append((px + run.x - fbox[0], py + run.y - fbox[1]), run.text,
                          font=FontCache.get(run.font_path or res.font_path), fontsize=run.size or res.size)
                decorations.extend(_decorations(run, res.size, color, to_page))
            for color, tw in own.items():
                tw.write_text(page, color=color, morph=(fitz.Point(px, py), fitz.Matrix(a)))
        else:
            for run in res.runs:
                if not run.text:
                    continue
                color = _run_color(run, base_color)
                tw = writers.get(color) or writers.setdefault(color, fitz.TextWriter(page.rect))
                tw.append((run.x, run.y), run.text, font=FontCache.get(run.font_path or res.font_path),
                          fontsize=run.size or res.size)
                decorations.extend(_decorations(run, res.size, color, lambda x, y: fitz.Point(x, y)))
        stats['text_blocks'] += 1
        if blk.caution:
            stats['caution'] += 1
    for color, tw in writers.items():
        tw.write_text(page, color=color)
    for p0, p1, color, width in decorations:
        page.draw_line(p0, p1, color=color, width=width, overlay=True)
    return stats


def _run_color(run, base_color: tuple) -> tuple:
    st = run.style
    rgb = st.rgb() if st is not None else None
    return tuple(c / 255 for c in rgb) if rgb else base_color


def _decorations(run, size: float, color: tuple, to_page) -> list:
    """Underline / strike-through segments of an inline-styled run (Times-like metrics:
    underline 0.17 em below the baseline (clear of the Vietnamese dot below), strike at 0.26 em above, 0.05 em thick)."""
    st = run.style
    if st is None or not (st.underline or st.strike) or not run.text.strip():
        return []
    lead = len(run.text) - len(run.text.lstrip())
    trail = len(run.text) - len(run.text.rstrip())
    sz = run.size or size
    x0 = run.x + (run.width * lead / len(run.text) if lead else 0.0)
    x1 = run.x + run.width - (run.width * trail / len(run.text) if trail else 0.0)
    w = max(0.4, 0.05 * sz)
    out = []
    for on, dy in ((st.underline, 0.17 * sz), (st.strike, -0.26 * sz)):
        if on:
            out.append((to_page(x0, run.y + dy), to_page(x1, run.y + dy), color, w))
    return out


def _cover_placement(page: fitz.Page, im: Dict) -> None:
    """Shared xref: white-out only this placement (other placements must stay intact)."""
    page.draw_rect(fitz.Rect(im['bbox']), color=None, fill=(1, 1, 1), overlay=True)


def render_pdf(proj: ProjPdfTrans, out_path: str, pages: Optional[Iterable[int]] = None,
               default_font_path: str = '', progress: Optional[Callable[[int], None]] = None,
               stop_event=None) -> Dict:
    src = fitz.open(proj.pdf_path)
    usage: Dict[int, int] = {}
    for p in src:
        for info in image_infos(p):
            if info.get('xref'):
                usage[int(info['xref'])] = usage.get(int(info['xref']), 0) + 1
    pages = list(range(src.page_count)) if pages is None else list(pages)
    total = {'pages': 0, 'text_blocks': 0, 'images_replaced': 0, 'images_moved': 0, 'caution': 0}
    for i in pages:
        if stop_event is not None and stop_event.is_set():
            break
        if proj.is_removed(i):
            continue
        st = render_page(src, proj, i, default_font_path, usage)
        total['pages'] += 1
        for k, v in st.items():
            total[k] += v
        if progress:
            progress(i)
    removed = proj.removed_pages()
    if removed and len(removed) < src.page_count:
        src.delete_pages(removed)  # pages removed in the page list are left out of the output
        total['pages_removed'] = len(removed)
    src.subset_fonts()
    os.makedirs(osp.dirname(osp.abspath(out_path)), exist_ok=True)
    tmp = out_path + '.tmp'
    src.save(tmp, garbage=3, deflate=True)
    src.close()
    os.replace(tmp, out_path)
    total['output'] = out_path
    return total


def render_page_preview(proj: ProjPdfTrans, page_idx: int, dpi: float = 144, default_font_path: str = ''):
    """Render one translated page in RAM (canvas 'view render' mode)."""
    from .document import pixmap_to_ndarray
    src = fitz.open(proj.pdf_path)
    usage: Dict[int, int] = {}
    for info in image_infos(src[page_idx]):
        if info.get('xref'):
            usage[int(info['xref'])] = usage.get(int(info['xref']), 0) + 1
    render_page(src, proj, page_idx, default_font_path, usage)
    pix = unrotated_pixmap(src[page_idx], dpi)
    arr = pixmap_to_ndarray(pix)
    src.close()
    return arr
