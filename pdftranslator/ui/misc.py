"""Theme / icon helpers ported from BallonsTranslator ``ui/misc.py``."""
import json
import os
import os.path as osp
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from qtpy.QtGui import QImage, QPixmap

from pdftranslator.utils import shared
from pdftranslator.utils.config import pcfg


def hex2rgb(h: str):
    return tuple(int(h[1 + i:1 + i + 2], 16) for i in (0, 2, 4))


THEMED_ICON_CACHE_DIR = osp.join(shared.cache_dir, 'icons')

LIGHTFILL_ACTIVE = "fill=\"#697187\""
LIGHTFILL = "fill=\"#b3b6bf\""
DARKFILL_ACTIVE = "fill=\"#96a4cd\""
DARKFILL = "fill=\"#697186\""

ICONREVERSE_DICT_LIGHT2DARK = {LIGHTFILL_ACTIVE: DARKFILL_ACTIVE, LIGHTFILL: DARKFILL}
ICONREVERSE_DICT_DARK2LIGHT = {DARKFILL_ACTIVE: LIGHTFILL_ACTIVE, DARKFILL: LIGHTFILL}
THEMED_ICON_LIST: List[str] = []
THEMED_ICON_READY = set()
STYLESHEET_ICON_PATTERN = re.compile(r'url\((["\']?)(?:resources/)?icons/([^)"\']+)\1\)')


def _default_theme() -> str:
    return 'eva-dark' if pcfg.darkmode else 'eva-light'


def _resolve_theme(theme: str = None) -> str:
    return theme or _default_theme()


def _themed_icon_cache_dir(theme: str) -> str:
    return osp.join(THEMED_ICON_CACHE_DIR, theme)


def _list_svg_icons() -> List[str]:
    if not THEMED_ICON_LIST:
        for filename in os.listdir(shared.ICON_DIR):
            if Path(filename).suffix.lower() == '.svg':
                THEMED_ICON_LIST.append(filename)
    return THEMED_ICON_LIST


def ensure_themed_icons(theme: str):
    theme = _resolve_theme(theme)
    if theme in THEMED_ICON_READY:
        return
    cache_dir = _themed_icon_cache_dir(theme)
    os.makedirs(cache_dir, exist_ok=True)
    if theme == 'eva-dark':
        pattern = re.compile(re.escape(LIGHTFILL) + '|' + re.escape(LIGHTFILL_ACTIVE))
        rep_dict = ICONREVERSE_DICT_LIGHT2DARK
    else:
        pattern = re.compile(re.escape(DARKFILL) + '|' + re.escape(DARKFILL_ACTIVE))
        rep_dict = ICONREVERSE_DICT_DARK2LIGHT
    for filename in _list_svg_icons():
        src_path = osp.join(shared.ICON_DIR, filename)
        cache_path = osp.join(cache_dir, filename)
        with open(src_path, 'r', encoding='utf-8') as f:
            svg_content = pattern.sub(lambda m: rep_dict[m.group()], f.read())
        if osp.exists(cache_path):
            with open(cache_path, 'r', encoding='utf-8') as f:
                if f.read() == svg_content:
                    continue
        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write(svg_content)
    THEMED_ICON_READY.add(theme)


def themed_icon_path(filename: str, theme: str = None) -> str:
    theme = _resolve_theme(theme)
    ensure_themed_icons(theme)
    return osp.join(_themed_icon_cache_dir(theme), filename)


def themed_icon_url(filename: str, theme: str = None) -> str:
    return '"' + Path(themed_icon_path(filename, theme)).as_posix().replace('"', '\\"') + '"'


def icon_url(filename: str) -> str:
    return '"' + Path(osp.join(shared.ICON_DIR, filename)).as_posix().replace('"', '\\"') + '"'


def _replace_stylesheet_icon_url(matched, theme: str) -> str:
    filename = matched.group(2)
    if Path(filename).suffix.lower() == '.svg':
        return f'url({themed_icon_url(filename, theme)})'
    return f'url({icon_url(filename)})'


def parse_stylesheet(theme: str = '') -> str:
    with open(shared.STYLESHEET_PATH, 'r', encoding='utf-8') as f:
        stylesheet = f.read()
    with open(shared.THEME_PATH, 'r', encoding='utf8') as f:
        theme_dict: Dict = json.loads(f.read())
    if not theme or theme not in theme_dict:
        theme = list(theme_dict.keys())[0]
    tgt_theme: Dict = theme_dict[theme]
    ensure_themed_icons(theme)
    stylesheet = STYLESHEET_ICON_PATTERN.sub(lambda m: _replace_stylesheet_icon_url(m, theme), stylesheet)
    shared.FOREGROUND_FONTCOLOR = hex2rgb(tgt_theme['@qwidgetForegroundColor'])
    shared.SLIDERHANDLE_COLOR = hex2rgb(tgt_theme['@sliderHandleColor'])
    shared.BORDER_COLOR = hex2rgb(tgt_theme['@borderColor'])
    shared.WIDGET_BACKGROUND_COLOR = hex2rgb(tgt_theme['@widgetBackgroundColor'])
    for key, val in tgt_theme.items():
        stylesheet = stylesheet.replace(key, val)
    return stylesheet


def ndarray2pixmap(img: np.ndarray) -> QPixmap:
    """RGB/RGBA uint8 array -> QPixmap (data is copied, safe after ``img`` is freed)."""
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        qimg = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
    elif img.shape[2] == 4:
        qimg = QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    else:
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())
