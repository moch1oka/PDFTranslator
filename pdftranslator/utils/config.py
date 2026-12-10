"""Persistent program configuration (``config/config.json``).

Mirrors BallonsTranslator's ``pcfg`` singleton: a nested dataclass merged in place,
saved atomically (tmp + ``os.replace``). Unknown or malformed keys are warned about and
dropped; missing keys get defaults, so old config files keep working.
"""
from __future__ import annotations

import json
import os
import os.path as osp
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from typing import Any, Dict, List

from . import shared
from .logger import logger as LOGGER


@dataclass
class ModuleConfig:
    textdetector: str = 'pdftextlayer'
    ocr: str = 'none_ocr'
    inpainter: str = 'opencv-tela'
    translator: str = 'google'
    qualitychecker: str = 'basic'
    textdetector_params: Dict = field(default_factory=dict)
    ocr_params: Dict = field(default_factory=dict)
    inpainter_params: Dict = field(default_factory=dict)
    translator_params: Dict = field(default_factory=dict)
    qualitychecker_params: Dict = field(default_factory=dict)
    translate_source: str = 'English'
    translate_target: str = 'Tiếng Việt'
    enable_detect: bool = True
    enable_ocr: bool = True
    enable_inpaint: bool = True
    enable_translate: bool = True
    enable_fit: bool = True
    keep_existing_blocks: bool = True
    force_ocr: bool = False
    dedup_iou: float = 0.5
    dedup_contain: float = 0.8
    full_page_raster: bool = False
    keep_target_language: bool = True  # leave text already in the target language as it is
    keep_short_table_cells: bool = False  # table cells of 1-2 words stay as they are (grammar tables)

    def get_params(self, module_type: str) -> Dict:
        return getattr(self, f'{module_type}_params')

    def get_selected(self, module_type: str) -> str:
        return getattr(self, module_type)


@dataclass
class PdfConfig:
    raster_dpi: int = 144
    default_font_path: str = ''


@dataclass
class LayoutConfig:
    default_line_spacing: float = 1.15
    page_margin_pt: float = 18.0
    line_spacing_step: float = 0.01


@dataclass
class ProjectConfig:
    backup_keep: int = 10


@dataclass
class RenderConfig:
    output_suffix: str = '.vi.pdf'


@dataclass
class CacheConfig:
    dir: str = ''              # '' = <app>/.pdftrans_cache
    enabled: bool = True
    workers: int = 0           # page extraction processes, 0 = CPU count - 1 (max 8)


@dataclass
class UpdateConfig:
    check_on_startup: bool = True
    fork: str = 'moch1oka/PDFTranslator'   # GitHub "owner/repo" (or URL) updates come from
    branch: str = 'main'
    pypi_mirror: str = ''                  # index URL for pip (empty = pypi.org)
    hf_mirror: str = ''                    # Hugging Face endpoint for model downloads
    auto_install: bool = True              # install missing Python packages of a module when it is used


@dataclass
class ProgramConfig:
    darkmode: bool = False
    reopen_last_project: bool = False
    recent_proj_list: List[str] = field(default_factory=list)
    dont_ask: Dict[str, bool] = field(default_factory=dict)   # confirmations with "don't ask again"
    llm_profiles: Dict[str, Dict] = field(default_factory=dict)  # provider -> stored profile (llm_profiles.py)
    update: UpdateConfig = field(default_factory=UpdateConfig)
    module: ModuleConfig = field(default_factory=ModuleConfig)
    pdf: PdfConfig = field(default_factory=PdfConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    project: ProjectConfig = field(default_factory=ProjectConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)

    def to_dict(self) -> Dict:
        return asdict(self)

    def merge(self, data: Dict) -> None:
        _merge_dataclass(self, data, 'config')

    def load(self, path: str = None) -> None:
        path = path or shared.CONFIG_PATH
        if not osp.exists(path):
            return
        try:
            with open(path, 'r', encoding='utf8') as f:
                data = json.load(f)
        except Exception as e:  # never replace a broken file with defaults silently
            LOGGER.warning(f'Failed to read config {path}: {e}; using defaults (file left untouched).')
            return
        if isinstance(data, dict):
            migrate_renamed_modules(data)
            self.merge(data)

    def save(self, path: str = None) -> None:
        path = path or shared.CONFIG_PATH
        os.makedirs(osp.dirname(path), exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf8') as f:
            # module param metadata may carry python types (e.g. 'data_type'); store their names
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2,
                      default=lambda o: o.__name__ if isinstance(o, type) else str(o))
        os.replace(tmp, path)


# modules renamed since a release: module type -> {old key: new key}
RENAMED_MODULES = {'ocr': {'google_lens_exp': 'google_lens'}}
# params a module no longer has, dropped quietly (else every start warns "Found invalid ... config"):
# module type -> {module key: removed param keys}
REMOVED_PARAMS = {'ocr': {'google_lens': ('delay', 'target_language')}}   # -> min_interval, language


def migrate_renamed_modules(data: Dict) -> None:
    """Point a saved config at the new names of renamed modules (selection and saved params).

    >>> d = {'module': {'ocr': 'google_lens_exp', 'ocr_params': {'google_lens_exp': {'threads': 4}}}}
    >>> migrate_renamed_modules(d); d['module']
    {'ocr': 'google_lens', 'ocr_params': {'google_lens': {'threads': 4}}}
    >>> d = {'module': {'ocr_params': {'google_lens_exp': {'delay': 1.5, 'target_language': 'ja', 'proxy': ''}}}}
    >>> migrate_renamed_modules(d); d['module']['ocr_params']
    {'google_lens': {'proxy': ''}}
    """
    m = data.get('module')
    if not isinstance(m, dict):
        return
    for mtype, names in RENAMED_MODULES.items():
        params = m.get(f'{mtype}_params')
        for old, new in names.items():
            if m.get(mtype) == old:
                m[mtype] = new
            if isinstance(params, dict) and old in params:
                saved = params.pop(old)
                params.setdefault(new, saved)
    for mtype, mods in REMOVED_PARAMS.items():
        params = m.get(f'{mtype}_params')
        for key, gone in mods.items():
            saved = params.get(key) if isinstance(params, dict) else None
            if isinstance(saved, dict):
                for k in gone:
                    saved.pop(k, None)


def _merge_dataclass(obj: Any, data: Dict, prefix: str) -> None:
    valid = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in valid:
            LOGGER.warning(f'Unknown config key ignored: {prefix}.{key}')
            continue
        current = getattr(obj, key)
        if is_dataclass(current):
            if isinstance(value, dict):
                _merge_dataclass(current, value, f'{prefix}.{key}')
            else:
                LOGGER.warning(f'Malformed config section ignored: {prefix}.{key}')
            continue
        if current is None or isinstance(value, type(current)) or (isinstance(current, float) and isinstance(value, int)):
            setattr(obj, key, type(current)(value) if isinstance(current, float) else value)
        else:
            try:
                setattr(obj, key, type(current)(value))
            except Exception:
                LOGGER.warning(f'Invalid value for {prefix}.{key}: {value!r}; keeping default.')


pcfg = ProgramConfig()
