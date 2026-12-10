"""OneOCR: the offline OCR of Windows 11's Snipping Tool (after owocr / AuroraWright/oneocr and
LunaTranslator's SnippingTool engine). Good on printed Latin (Vietnamese included), CJK and
more, no GPU, no download of its own.

Needs three files of Snipping Tool: oneocr.dll, oneocr.onemodel, onnxruntime.dll. They are taken
from (first that has all three): ``data/models/oneocr``, ``~/.config/oneocr`` (owocr's folder),
or the installed Snipping Tool (copied into data/models/oneocr, as owocr does). Runs in a child
process: see oneocr_worker.py.
"""
from __future__ import annotations

import json
import os
import os.path as osp
import shutil
import struct
import subprocess
import sys
import threading

import numpy as np

from pdftranslator.utils.shared import PROGRAM_PATH

from ..exceptions import ModuleRunError
from .base import OCRBase, fit_size, join_rows, quad_box, register_OCR

FILES = ('oneocr.dll', 'oneocr.onemodel', 'onnxruntime.dll')
MODEL_DIR = osp.join(PROGRAM_PATH, 'data', 'models', 'oneocr')
HOW_TO = ('OneOCR needs Windows 11\'s Snipping Tool (Microsoft Store: "Snipping Tool"), or its files '
          'oneocr.dll, oneocr.onemodel and onnxruntime.dll (from the SnippingTool folder of the '
          f'Microsoft.ScreenSketch package) in {MODEL_DIR}.')


def _has_all(d: str) -> bool:
    return bool(d) and all(osp.isfile(osp.join(d, f)) for f in FILES)


def _snipping_tool_dir() -> str:
    """SnippingTool folder of the installed Microsoft.ScreenSketch package, '' when absent."""
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command',
                            '(Get-AppxPackage Microsoft.ScreenSketch).InstallLocation'],
                           capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        base = r.stdout.strip().splitlines()[-1].strip() if r.stdout.strip() else ''
    except Exception:
        return ''
    return osp.join(base, 'SnippingTool') if base else ''


def find_files() -> str:
    """Folder holding the three OneOCR files, copying them from Snipping Tool when needed;
    ModuleRunError with what to do when there are none."""
    for d in (MODEL_DIR, osp.join(osp.expanduser('~'), '.config', 'oneocr')):
        if _has_all(d):
            return d
    src = _snipping_tool_dir()
    if not _has_all(src):
        raise ModuleRunError(HOW_TO)
    os.makedirs(MODEL_DIR, exist_ok=True)
    for f in FILES:
        shutil.copy2(osp.join(src, f), osp.join(MODEL_DIR, f))
    return MODEL_DIR


@register_OCR('oneocr')
class OCROneOCR(OCRBase):
    params = {
        'description': "Windows 11 Snipping Tool's offline OCR (OneOCR). Uses the installed Snipping Tool.",
    }

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self._proc = None
        self._lock = threading.Lock()

    def all_model_loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _load_model(self):
        if self.all_model_loaded():
            return
        if sys.platform != 'win32':
            raise ModuleRunError('oneocr only runs on Windows 10/11.')
        folder = find_files()
        self._proc = subprocess.Popen(
            [sys.executable, '-m', 'pdftranslator.modules.ocr.oneocr_worker', folder],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))),
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        hello = self._answer()
        if 'error' in hello:
            self.unload_model()
            raise ModuleRunError(f'oneocr could not start: {hello["error"]}. {HOW_TO}')

    def unload_model(self, empty_cache=False) -> bool:
        p, self._proc = self._proc, None
        if p is None:
            return False
        try:
            if p.poll() is None:
                p.stdin.write(struct.pack('<II', 0, 0))
                p.stdin.flush()
                p.wait(timeout=5)
        except Exception:
            p.kill()
        return True

    def _answer(self) -> dict:
        head = self._proc.stdout.read(4)
        if len(head) < 4:
            raise ModuleRunError('oneocr: the OCR process stopped (Snipping Tool files from another Windows version?)')
        n = struct.unpack('<I', head)[0]
        return json.loads(self._proc.stdout.read(n).decode('utf-8'))

    def ocr_img(self, img: np.ndarray) -> str:
        if img is None or img.size == 0:
            return ''
        img = fit_size(np.ascontiguousarray(img[..., :3]), 50, 10000)  # the DLL refuses < 50 px
        h, w = img.shape[:2]
        bgra = np.dstack([img[..., ::-1], np.full((h, w), 255, np.uint8)])
        with self._lock:
            if not self.all_model_loaded():
                self._load_model()
            self._proc.stdin.write(struct.pack('<II', w, h) + bgra.tobytes())
            self._proc.stdin.flush()
            ans = self._answer()
        if 'error' in ans:
            raise ModuleRunError(f'oneocr: {ans["error"]}')
        return join_rows([(l['text'], quad_box(l['box']) if l.get('box') else None) for l in ans['lines']], height=h)
