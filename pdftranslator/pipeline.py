"""Pipeline core shared by the UI worker thread and headless mode (BT ``ModuleManager``
run loop, rewritten per page for PDF).

Order per page (spec 2 / doc 02): detect -> OCR -> inpaint -> translate -> fit. Quality
check runs on a page range afterwards. ``finish_code`` bits let CONTINUE skip done steps.
"""
from __future__ import annotations

import copy
import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from pdftranslator.modules import build_module
from pdftranslator.modules.exceptions import ModuleRunError
from pdftranslator.textfit.fit import FitOptions, fit_page
from pdftranslator.utils.config import pcfg
from pdftranslator.utils.logger import logger as LOGGER
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans, RunStatus
from pdftranslator.utils.textblock import merge_detections, sort_blocks

STEPS = ('detect', 'ocr', 'inpaint', 'translate', 'fit')

STEP_FLAG = {'detect': RunStatus.FIN_DET, 'ocr': RunStatus.FIN_OCR, 'inpaint': RunStatus.FIN_INPAINT,
             'translate': RunStatus.FIN_TRANSLATE, 'fit': RunStatus.FIN_FIT}
MODULE_OF_STEP = {'detect': 'textdetector', 'ocr': 'ocr', 'inpaint': 'inpainter', 'translate': 'translator'}


@dataclass
class RunOptions:
    pages: Optional[List[int]] = None        # None = all
    steps: Dict[str, bool] = field(default_factory=lambda: {s: True for s in STEPS})
    continue_mode: bool = False              # skip steps already finished on a page
    keep_existing_blocks: bool = True
    force_ocr: bool = False
    full_page_raster: bool = False

    @classmethod
    def from_config(cls, pages=None, continue_mode=False) -> 'RunOptions':
        m = pcfg.module
        return cls(pages=pages, continue_mode=continue_mode,
                   steps={'detect': m.enable_detect, 'ocr': m.enable_ocr, 'inpaint': m.enable_inpaint,
                          'translate': m.enable_translate, 'fit': m.enable_fit},
                   keep_existing_blocks=m.keep_existing_blocks, force_ocr=m.force_ocr,
                   full_page_raster=m.full_page_raster)


class ModuleCache:
    """Keeps one instance per (type, key); rebuilt when the selection changes (BT keeps
    module instances alive across runs so models are loaded once)."""

    def __init__(self):
        self._mods: Dict[str, object] = {}
        self.lock = threading.Lock()

    def unload_all(self) -> int:
        """Drop every loaded model (Settings > General > Free VRAM); returns how many
        modules had one. The next run loads them again."""
        n = 0
        with self.lock:
            for m in self._mods.values():
                try:
                    n += bool(m.unload_model(empty_cache=True))
                except Exception:
                    pass
            self._mods.clear()
        import gc
        gc.collect()
        try:
            import sys
            torch = sys.modules.get('torch')
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return n

    def get(self, module_type: str):
        key = pcfg.module.get_selected(module_type)
        with self.lock:
            m = self._mods.get(module_type)
            if m is None or m.name != key:
                params = pcfg.module.get_params(module_type).get(key) or {}
                kwargs = {}
                if module_type == 'translator':
                    kwargs = {'lang_source': pcfg.module.translate_source, 'lang_target': pcfg.module.translate_target}
                m = build_module(module_type, key, params, **kwargs)
                self._mods[module_type] = m
            else:
                # keep live params in sync with the config panel
                for k, v in (pcfg.module.get_params(module_type).get(key) or {}).items():
                    if k in (m.params or {}) and isinstance(v, dict) and 'value' in v:
                        m.set_param_value(k, v['value'])
                if module_type == 'translator':
                    m.set_languages(pcfg.module.translate_source, pcfg.module.translate_target)
            return m


Callback = Callable[..., None]


class Pipeline:
    def __init__(self, proj: ProjPdfTrans, modules: Optional[ModuleCache] = None,
                 on_progress: Optional[Callback] = None, on_page_done: Optional[Callback] = None):
        self.proj = proj
        self.modules = modules or ModuleCache()
        self.stop_event = threading.Event()
        self._warnings: List = []
        self.on_progress = on_progress or (lambda *a, **k: None)   # (page_idx, step, done, total)
        self.on_page_done = on_page_done or (lambda *a, **k: None)  # (page_idx)

    def stop(self) -> None:
        self.stop_event.set()

    # ---- single steps -------------------------------------------------------
    def run_detect(self, i: int, opts: RunOptions) -> None:
        page = self.proj.page(i)
        det = self.modules.get('textdetector')
        existing = page.blocks if opts.keep_existing_blocks else [b for b in page.blocks if b.locked]
        res = det.detect_page(self.proj, i, existing, self.stop_event, full_page_raster=opts.full_page_raster) \
            if _accepts_full_page(det) else det.detect_page(self.proj, i, existing, self.stop_event)
        for w in getattr(res, 'warnings', None) or []:
            LOGGER.warning(f'page {i + 1} detect: {w}')
            self._warnings.append((i, 'detect', w))
        from pdftranslator.modules.inpaint.base import set_block_colors_from_image
        old = {id(b) for b in existing}
        set_block_colors_from_image(self.proj, i, [b for b in res.blocks if id(b) not in old])
        with self.proj.lock:
            page.blocks = merge_detections(existing, res.blocks, pcfg.module.dedup_iou, pcfg.module.dedup_contain)
            from pdftranslator.utils.textblock import harmonize_label_sizes
            W, H = page.size_pt or (0, 0)
            scans = {im['xref'] for im in page.images
                     if W and H and (im['bbox'][2] - im['bbox'][0]) * (im['bbox'][3] - im['bbox'][1]) >= 0.6 * W * H}
            harmonize_label_sizes([b for b in page.blocks if id(b) not in old], scans=scans)
            for (xref, occ), mask in res.masks.items():
                old = self.proj.load_mask(i, xref, occ) if opts.keep_existing_blocks else None
                if old is not None and old.shape == mask.shape:
                    import numpy as np
                    mask = np.maximum(old, mask)
                self.proj.save_mask(i, xref, occ, mask)

    def run_ocr(self, i: int, opts: RunOptions) -> None:
        """OCR boxes read from images that have no text yet; with ``force_ocr`` every image box
        and the boxes of a scan's hidden OCR layer (``pdf_hidden``), whose text came from some
        earlier OCR and is often wrong ("ngưòi" for "người"): the OCR module reads them again
        from the original pixels, line by line. A hidden box the module reads nothing in keeps
        its layer text."""
        page = self.proj.page(i)
        todo = [b for b in page.blocks if not b.locked and (
            (b.source == 'image' and (opts.force_ocr or not b.has_text()))
            or (b.source == 'pdf_hidden' and opts.force_ocr))]
        if not todo:
            return
        before = {id(b): (list(b.text), copy.deepcopy(b.lines), list(b.xyxy), b.font_size, b.line_spacing)
                  for b in todo if b.source == 'pdf_hidden'}
        self.modules.get('ocr').ocr_page(self.proj, i, todo, self.stop_event)
        for b in todo:
            if id(b) in before and not b.has_text():
                b.text, b.lines, b.xyxy, b.font_size, b.line_spacing = before[id(b)]

    def mark_keep_original(self, i: int) -> int:
        """Flag blocks already written in the target language, or with nothing to translate
        (bullets, page numbers, panel letters), or short table cells when that option is on,
        as 'auto'; hand-set flags ('user', 'never') stay.
        Returns how many blocks are kept as they are."""
        from pdftranslator.utils.langcheck import already_in_language, clearly_foreign, nothing_to_translate
        on, tgt = pcfg.module.keep_target_language, pcfg.module.translate_target
        blocks = self.proj.page(i).blocks
        texts = {b.id: b.translation_input() for b in blocks if b.has_text()}
        same = {k for k, t in texts.items() if already_in_language(t, tgt)}
        total = sum(len(t) for t in texts.values())
        # a page mostly in the target language already: only clearly foreign text is translated
        mostly = total > 0 and sum(len(texts[k]) for k in same) >= 0.5 * total
        # words the target-language text of the page itself uses as they are ("So sánh
        # Sarcoidosis với Lymphoma"): a table header "Sarcoidosis" needs no translation
        own = {w.casefold() for k in same for w in re.findall(r'\w+', texts[k])} if mostly else set()
        hidden = any(b.source == 'pdf_hidden' for b in blocks)
        n = 0
        for b in blocks:
            if b.keep_original not in ('user', 'never') and not b.locked and b.id in texts:
                t = texts[b.id]
                if b.source in ('pdf_hidden', 'image'):
                    # only handwriting / specks besides dotted blanks ("..... Tht~ --~~.? ....",
                    # an answer written on a line): nothing to translate, the pixels stay
                    from pdftranslator.utils.ocrfix import fix_ocr_text
                    if nothing_to_translate(fix_ocr_text(t, pcfg.module.translate_source).replace('.', ' ')):
                        t = ''
                # on such a page a lone lower-case word is the tail of a target-language line
                # ("Thùy đỉnh, vỏ trán trước, hồi đai, / amydala"), not a foreign label
                tail = mostly and len(t.split()) == 1 and t.strip()[:1].islower()
                words = re.findall(r'\w+', t)
                tail = tail or (mostly and 0 < len(words) <= 3 and all(w.casefold() in own for w in words))
                # a lone abbreviation ("RV", "LA") or a boxed number OCR'd as capitals ("CD"
                # for "1" -> "Đĩa CD"): nothing to translate
                abbr = re.fullmatch(r'[A-Z]{1,3}', t.strip()) is not None
                # a sign drawn in an illustration of a scan ("IMMIGRATION", "RECEPTION"): part
                # of the art (the scan's OCR layer skipped it), small and often tilted - erasing
                # it wipes the sign board and the translation never fits it
                sign = b.source == 'image' and not b.bubble and not b.role and hidden \
                    and re.fullmatch(r'[A-Z]{4,}', t.strip()) is not None
                keep = on and (nothing_to_translate(t) or b.id in same or tail or abbr or sign
                               or (mostly and not clearly_foreign(t, tgt)))
                cell = pcfg.module.keep_short_table_cells and b.role == 'table_cell' and len(t.split()) <= 2
                b.keep_original = 'auto' if keep or cell else ''
            n += b.keeps_original
        return n

    def run_inpaint(self, i: int, opts: RunOptions) -> None:
        from pdftranslator.modules.inpaint.base import mark_bubbles
        mark_bubbles(self.proj, i)
        self.mark_keep_original(i)
        self.modules.get('inpainter').inpaint_page(self.proj, i, self.stop_event)

    def run_translate(self, i: int, opts: RunOptions) -> None:
        self.mark_keep_original(i)
        blocks = self.proj.page(i).blocks
        self.modules.get('translator').translate_blocks(blocks, self.stop_event, proj=self.proj, page_idx=i)
        # text in an image that came back unchanged (a name, a code) keeps its original
        # pixels: inpaint the page again without it
        if opts.steps.get('inpaint') and any(b.keep_original in ('same', 'unreadable')
                                             and b.source in ('image', 'pdf_hidden')
                                             for b in blocks):
            self.modules.get('inpainter').inpaint_page(self.proj, i, self.stop_event)

    def run_fit(self, i: int, opts: Optional[RunOptions] = None, only_ids=None, refit_manual: bool = False):
        rep = fit_page_blocks(self.proj, i, only_ids=only_ids, refit_manual=refit_manual)
        # text in an image the translation cannot fit at the original size without breaking a
        # word ("Đơ / n vị" on a narrow tab): the original pixels look better than a chopped
        # word - kept, flagged for a hand fix, the page inpainted again without it
        if only_ids is None and opts is not None and opts.steps.get('inpaint') and keep_unfit(self.proj.page(i).blocks):
            self.modules.get('inpainter').inpaint_page(self.proj, i, self.stop_event)
        return rep

    # ---- driver ---------------------------------------------------------------
    def run(self, opts: RunOptions) -> Dict[str, List]:
        pages = opts.pages if opts.pages is not None else self.proj.page_keys()
        pages = [i for i in pages if not self.proj.is_removed(i)]
        steps = [s for s in STEPS if opts.steps.get(s)]
        errors: List = []
        self._warnings = []
        self.stop_event.clear()
        for n, i in enumerate(pages):
            if self.stop_event.is_set():
                break
            page = self.proj.page(i)
            for s in steps:
                if self.stop_event.is_set():
                    break
                if opts.continue_mode and page.finish_code & STEP_FLAG[s]:
                    continue
                self.on_progress(i, s, n, len(pages))
                try:
                    getattr(self, f'run_{s}')(i, opts)
                except ModuleRunError as e:
                    LOGGER.error(f'page {i + 1} {s}: {e}')
                    errors.append((i, s, str(e)))
                    break  # later steps of this page depend on this one
                except Exception as e:
                    LOGGER.exception(f'page {i + 1} {s} failed')
                    errors.append((i, s, f'{type(e).__name__}: {e}'))
                    break
                if self.stop_event.is_set():
                    break
                with self.proj.lock:
                    self.proj.update_page_progress(i, STEP_FLAG[s])
                    if s in ('detect', 'ocr'):  # new text invalidates later steps
                        later = [STEP_FLAG[x] for x in STEPS[STEPS.index(s) + 1:]]
                        for f in later:
                            page.finish_code &= ~int(f)
            with self.proj.lock:
                page.blocks = sort_blocks(page.blocks)
                self.proj.save(backup=False)
            self.on_page_done(i)
        return {'errors': errors, 'warnings': list(self._warnings), 'stopped': self.stop_event.is_set()}

    def run_qc(self, pages: List[int], apply: bool = True):
        from pdftranslator.utils.project_patcher import ProjectPatcher
        qc = self.modules.get('qualitychecker')
        res = qc.check(self.proj, pages, self.stop_event)
        out = {'report': res.report, 'patches': res.patches, 'applied': [], 'rejected': [], 'backup': None}
        if apply and res.patches:
            patcher = ProjectPatcher(self.proj, backup_keep=pcfg.project.backup_keep)
            r = patcher.apply(res.patches)
            out.update(applied=r['applied'], rejected=r['rejected'], backup=patcher.last_backup)
            # translations changed by QC need a refit
            changed = {}
            for p in r['applied']:
                if p.attr in ('translation', 'font_size', 'line_spacing', 'letter_spacing', 'align', 'xyxy'):
                    changed.setdefault(p.page, set()).add(p.block_id)
            for pg, ids in changed.items():
                self.run_fit(pg, RunOptions(), only_ids=ids)
            if changed:
                self.proj.save()
        return out

    def render(self, out_path: Optional[str] = None, pages=None, progress=None) -> str:
        from pdftranslator.pdf.renderer import render_pdf
        out_path = out_path or self.proj.output_pdf_path(pcfg.render.output_suffix)
        render_pdf(self.proj, out_path, pages=pages, default_font_path=pcfg.pdf.default_font_path,
                   progress=progress, stop_event=self.stop_event)
        return out_path


def keep_unfit(blocks) -> int:
    """Blocks in an image whose fit was reverted with a word wider than the box: kept as
    they are (``keep_original = 'unfit'``). Returns how many.

    >>> from pdftranslator.utils.textblock import PdfTextBlock
    >>> b = PdfTextBlock([0, 0, 20, 30], source='image', font_size=12, text=['Unit 79'], translation='Đơn vị 79')
    >>> b.fit_state = 'reverted'
    >>> keep_unfit([b]), b.keep_original, b.translation
    (1, 'unfit', '')
    >>> c = PdfTextBlock([0, 0, 200, 30], source='image', font_size=12, text=['Unit 79'], translation='Bài 79')
    >>> c.fit_state = 'reverted'
    >>> keep_unfit([c]), c.keep_original
    (0, '')
    """
    from pdftranslator.textfit.fit import block_font_path
    from pdftranslator.textfit.metrics import TextMeasure
    n = 0
    for b in blocks:
        if b.source != 'image' or b.fit_state != 'reverted' or b.locked or b.keep_original in ('user', 'never') \
                or not b.translation.strip() or getattr(b, 'direction', 'h') == 'v':
            continue
        try:
            m = TextMeasure(block_font_path(b, pcfg.pdf.default_font_path), b.font_size)
        except Exception:
            continue
        if any(m.width(w) > (b.x1 - b.x0) + 0.01 for w in b.plain_translation.split()):
            b.translation, b.keep_original = '', 'unfit'
            b.fit_state = 'none'
            b.caution = {'code': 'fit_unfit_kept', 'message': 'Bản dịch không vừa khung trong ảnh ở cỡ chữ gốc '
                                                                '(phải bẻ giữa từ); đã giữ chữ gốc, cần sửa tay.'}
            n += 1
    return n


def fit_page_blocks(proj: ProjPdfTrans, i: int, only_ids=None, refit_manual: bool = False):
    """Full-page fit restarts from the original geometry (deterministic); refitting a few
    blocks (UI edit, QC patch) keeps every other object where it currently is."""
    page = proj.page(i)
    fo = FitOptions(page_w=page.size_pt[0], page_h=page.size_pt[1], margin=pcfg.layout.page_margin_pt,
                    step=pcfg.layout.line_spacing_step, default_font_path=pcfg.pdf.default_font_path,
                    reset=only_ids is None, refit_manual=refit_manual)
    with proj.lock:
        return fit_page(page.blocks, page.images, fo, only_ids=only_ids)


def _accepts_full_page(det) -> bool:
    import inspect
    try:
        return 'full_page_raster' in inspect.signature(det.detect_page).parameters
    except (TypeError, ValueError):
        return False
