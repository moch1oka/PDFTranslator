"""Process-wide constants and UI hooks (ported from BallonsTranslator ``utils/shared.py``).

Only values used by PDF Translator are kept; manga/LLM-account specific hooks were dropped.
"""
from typing import Dict, Iterable, List, Optional
import os
import os.path as osp
import sys
from pathlib import Path


def _resolve_program_path() -> str:
    env_root = os.environ.get('PDFTRANS_APP_ROOT')
    candidates = []
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend(Path(__file__).resolve().parents)
    for candidate in candidates:
        if (candidate / 'resources' / 'icons').exists() and (candidate / 'pdftranslator').exists():
            return str(candidate.resolve())
    return str(Path(__file__).resolve().parents[2])


PROGRAM_PATH = _resolve_program_path()
RESOURCE_DIR = osp.join(PROGRAM_PATH, 'resources')
ICON_DIR = osp.join(RESOURCE_DIR, 'icons')
ICON_PATH = osp.join(ICON_DIR, 'logo.svg')
LOGGING_PATH = osp.join(PROGRAM_PATH, 'logs')
DATA_DIR = osp.join(PROGRAM_PATH, 'data')
MODEL_DIR = osp.join(DATA_DIR, 'models')
FONT_DIR = osp.join(PROGRAM_PATH, 'fonts')

STYLESHEET_PATH = osp.join(RESOURCE_DIR, 'stylesheet.css')
THEME_PATH = osp.join(RESOURCE_DIR, 'themes.json')
CONFIG_PATH = osp.join(PROGRAM_PATH, 'config', 'config.json')

CONFIG_FONTSIZE_HEADER = 15
CONFIG_FONTSIZE_TABLE = 13
CONFIG_FONTSIZE_CONTENT = 13
CONFIG_CONTENT_MARGIN = 27
CONFIG_CONTENT_MARGINS = (CONFIG_CONTENT_MARGIN,) * 4
CONFIG_CONTENT_ROW_SPACING = 6

CONFIG_COMBOBOX_HEIGHT = 26
CONFIG_COMBOBOX_SHORT = 180
CONFIG_COMBOBOX_MIDEAN = 300
CONFIG_COMBOBOX_LONG = 420

_size2width = {
    'short': CONFIG_COMBOBOX_SHORT,
    'median': CONFIG_COMBOBOX_MIDEAN,
    'long': CONFIG_COMBOBOX_LONG,
}


def size2width(size: str) -> int:
    return _size2width.get(size, CONFIG_COMBOBOX_MIDEAN)


HORSLIDER_FIXHEIGHT = 36
WIDGET_SPACING_CLOSE = 8
TEXTEDIT_FIXWIDTH = 350

LEFTBAR_WIDTH = 48
LEFTBTN_WIDTH = 28

LDPI = 96.

DEFAULT_FONT_FAMILY = 'Times New Roman'
APP_DEFAULT_FONT = 'Segoe UI' if sys.platform == 'win32' else 'Sans Serif'

WINDOW_BORDER_WIDTH = 4
BOTTOMBAR_HEIGHT = 32
TITLEBAR_HEIGHT = 30

PAGELIST_THUMBNAIL_SIZE = 64

FLAG_QT6 = True

SLIDERHANDLE_COLOR = (85, 85, 96)
FOREGROUND_FONTCOLOR = (93, 93, 95)
BORDER_COLOR = (179, 182, 191)
WIDGET_BACKGROUND_COLOR = (235, 238, 245)

ON_MACOS = sys.platform == 'darwin'
ON_WINDOWS = sys.platform == 'win32'
ON_APPLE_SILICON = False
HEADLESS = False
DEBUG = False
args = None

cache_dir: str = osp.join(PROGRAM_PATH, '.pdftrans_cache')

runtime_widget_set = set()


def add_to_runtime_widget_set(widget):
    runtime_widget_set.add(widget)


def remove_from_runtime_widget_set(widget):
    if widget in runtime_widget_set:
        runtime_widget_set.remove(widget)


showed_exception = set()

# Set to MainWindow signals once the UI exists, so worker threads can report safely.
create_errdialog_in_mainthread = lambda *args, **kwargs: None
create_infodialog_in_mainthread = lambda *args, **kwargs: None

config_name_to_view_widget = {}
action_to_view_config_name = {}
register_view_widget = lambda *args, **kwargs: None
