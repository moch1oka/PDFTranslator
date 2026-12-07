"""The single path through which Quality checkers modify the project (spec 2.7).

Whitelisted attributes only, type/value validation, id match, locked blocks untouched,
JSON backup before writing (that backup is the undo point).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .logger import logger as LOGGER
from .textblock import ALIGNS, DIRECTIONS, PdfTextBlock

WHITELIST = ('translation', 'align', 'line_spacing', 'letter_spacing', 'font_size', 'xyxy', 'color', 'caution',
             'direction', 'bold', 'italic', 'text')


@dataclass
class BlockPatch:
    page: int
    block_id: str
    attr: str
    value: Any
    reason: str = ''


def _validate(attr: str, value: Any, page_size: Tuple[float, float]) -> Tuple[bool, Any, str]:
    try:
        if attr == 'translation':
            return isinstance(value, str), value, 'must be a string'
        if attr == 'text':
            ok = isinstance(value, list) and all(isinstance(x, str) for x in value)
            return ok, value, 'must be a list of strings'
        if attr == 'align':
            return value in ALIGNS, value, f'must be one of {ALIGNS}'
        if attr == 'direction':
            return value in DIRECTIONS, value, f'must be one of {DIRECTIONS}'
        if attr in ('line_spacing',):
            v = float(value)
            return 0.5 <= v <= 5, v, 'must be in [0.5, 5]'
        if attr == 'letter_spacing':
            v = float(value)
            return -0.5 <= v <= 3, v, 'must be in [-0.5, 3]'
        if attr == 'font_size':
            v = float(value)
            return 2 <= v <= 300, v, 'must be in [2, 300]'
        if attr == 'xyxy':
            v = [float(x) for x in value]
            w, h = page_size
            ok = len(v) == 4 and 0 <= v[0] < v[2] <= w and 0 <= v[1] < v[3] <= h
            return ok, v, 'must be 4 numbers inside the page with x0<x1, y0<y1'
        if attr == 'color':
            v = [int(x) for x in value]
            return len(v) == 3 and all(0 <= x <= 255 for x in v), v, 'must be [r,g,b] 0-255'
        if attr in ('bold', 'italic'):
            return isinstance(value, bool), value, 'must be boolean'
        if attr == 'caution':
            ok = value is None or (isinstance(value, dict) and isinstance(value.get('code', ''), str))
            return ok, value, 'must be null or {code, message}'
    except Exception as e:
        return False, value, str(e)
    return False, value, 'not allowed'


class ProjectPatcher:
    def __init__(self, proj, whitelist=WHITELIST, backup_keep: int = 10):
        self.proj = proj
        self.whitelist = set(whitelist)
        self.backup_keep = backup_keep
        self.last_backup: Optional[str] = None

    def apply(self, patches: List[BlockPatch], save: bool = True) -> Dict[str, List]:
        applied, rejected = [], []
        valid: List[Tuple[PdfTextBlock, BlockPatch, Any]] = []
        with self.proj.lock:
            for p in patches:
                if p.attr not in self.whitelist:
                    rejected.append((p, 'attribute not whitelisted'))
                    continue
                key = str(p.page)
                if key not in self.proj.pages:
                    rejected.append((p, 'page not found'))
                    continue
                page = self.proj.pages[key]
                blk = page.block_by_id(p.block_id)
                if blk is None:
                    rejected.append((p, 'block id not found'))
                    continue
                if blk.locked:
                    rejected.append((p, 'block locked'))
                    continue
                ok, v, why = _validate(p.attr, p.value, tuple(page.size_pt))
                if not ok:
                    rejected.append((p, why))
                    continue
                valid.append((blk, p, v))
            if valid and save:
                self.proj.save()  # make sure the file on disk is the pre-patch state
                self.last_backup = self.proj.backup(self.backup_keep)
            for blk, p, v in valid:
                setattr(blk, p.attr, v)
                if p.attr == 'translation' and blk.fit_state != 'manual':
                    blk.fit_state = 'none'
                if p.attr == 'text':
                    blk.normalize_lines()
                applied.append(p)
            if valid and save:
                self.proj.save()
        for p, why in rejected:
            LOGGER.warning(f'QC patch rejected ({why}): page {p.page} block {p.block_id} {p.attr}')
        return {'applied': applied, 'rejected': rejected}
