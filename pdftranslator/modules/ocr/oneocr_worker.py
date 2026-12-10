"""OneOCR (the OCR of Windows 11's Snipping Tool) in a child process.

ctypes binding after AuroraWright/oneocr (MIT). The DLL loads Snipping Tool's own
``onnxruntime.dll``; PDF Translator has already loaded pip's onnxruntime.dll of the same name,
and Windows would hand oneocr.dll that one instead (LunaTranslator runs it in a sub process for
the same reason). So: ``python -m pdftranslator.modules.ocr.oneocr_worker <dir>``.

Protocol over stdin/stdout, little endian: request = width u32, height u32, then width*height*4
bytes BGRA; width 0 ends the worker. Answer = u32 length + UTF-8 JSON
``{"lines": [{"text": str, "box": [x1, y1, ..., x4, y4]}], "error": str?}``. The first answer
(to no request) says whether the engine started.
"""
import ctypes
import json
import os
import struct
import sys
from ctypes import POINTER, Structure, byref, c_char, c_char_p, c_float, c_int32, c_int64, c_ubyte

FILES = ('oneocr.dll', 'oneocr.onemodel', 'onnxruntime.dll')
MODEL_KEY = b'kj)TGtrK>f]b[Piow.gU+nC@s""""""4'


class _Image(Structure):
    _fields_ = [('type', c_int32), ('width', c_int32), ('height', c_int32), ('_reserved', c_int32),
                ('step_size', c_int64), ('data_ptr', POINTER(c_ubyte))]


class _Box(Structure):
    _fields_ = [(n, c_float) for n in ('x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4')]


_I64P = POINTER(c_int64)
_SIGS = [
    ('CreateOcrInitOptions', [_I64P], c_int64),
    ('OcrInitOptionsSetUseModelDelayLoad', [c_int64, c_char], c_int64),
    ('CreateOcrPipeline', [c_char_p, c_char_p, c_int64, _I64P], c_int64),
    ('CreateOcrProcessOptions', [_I64P], c_int64),
    ('OcrProcessOptionsSetMaxRecognitionLineCount', [c_int64, c_int64], c_int64),
    ('RunOcrPipeline', [c_int64, POINTER(_Image), c_int64, _I64P], c_int64),
    ('GetOcrLineCount', [c_int64, _I64P], c_int64),
    ('GetOcrLine', [c_int64, c_int64, _I64P], c_int64),
    ('GetOcrLineContent', [c_int64, POINTER(c_char_p)], c_int64),
    ('GetOcrLineBoundingBox', [c_int64, POINTER(POINTER(_Box))], c_int64),
    ('ReleaseOcrResult', [c_int64], None),
]


class Engine:
    def __init__(self, folder: str):
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.SetDllDirectoryW(folder)  # onnxruntime.dll next to oneocr.dll
        self.dll = ctypes.WinDLL(os.path.join(folder, 'oneocr.dll'))
        for name, args, res in _SIGS:
            f = getattr(self.dll, name)
            f.argtypes, f.restype = args, res
        init = c_int64()
        self._ok(self.dll.CreateOcrInitOptions(byref(init)), 'init options')
        self._ok(self.dll.OcrInitOptionsSetUseModelDelayLoad(init, 0), 'model load option')
        self.pipeline = c_int64()
        model = ctypes.create_string_buffer(os.path.join(folder, 'oneocr.onemodel').encode())
        self._ok(self.dll.CreateOcrPipeline(model, ctypes.create_string_buffer(MODEL_KEY), init,
                                            byref(self.pipeline)), 'pipeline')
        self.opts = c_int64()
        self._ok(self.dll.CreateOcrProcessOptions(byref(self.opts)), 'process options')
        self._ok(self.dll.OcrProcessOptionsSetMaxRecognitionLineCount(self.opts, 1000), 'line count')

    @staticmethod
    def _ok(code, what):
        if code != 0:
            raise RuntimeError(f'OneOCR {what} failed (code {code})')

    def run(self, w: int, h: int, bgra: bytes) -> list:
        buf = (c_ubyte * len(bgra)).from_buffer_copy(bgra)
        img = _Image(type=3, width=w, height=h, _reserved=0, step_size=w * 4, data_ptr=buf)
        res = c_int64()
        if self.dll.RunOcrPipeline(self.pipeline, byref(img), self.opts, byref(res)) != 0:
            return []
        try:
            n = c_int64()
            if self.dll.GetOcrLineCount(res, byref(n)) != 0:
                return []
            out = []
            for i in range(n.value):
                line = c_int64()
                if self.dll.GetOcrLine(res, i, byref(line)) != 0:
                    continue
                txt = c_char_p()
                if self.dll.GetOcrLineContent(line, byref(txt)) != 0 or not txt.value:
                    continue
                bp = POINTER(_Box)()
                box = None
                if self.dll.GetOcrLineBoundingBox(line, byref(bp)) == 0 and bp:
                    b = bp.contents
                    box = [b.x1, b.y1, b.x2, b.y2, b.x3, b.y3, b.x4, b.y4]
                out.append({'text': txt.value.decode('utf-8', 'ignore'), 'box': box})
            return out
        finally:
            self.dll.ReleaseOcrResult(res)


def _send(out, obj) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
    out.write(struct.pack('<I', len(data)) + data)
    out.flush()


def _read(inp, n: int) -> bytes:
    buf = b''
    while len(buf) < n:
        chunk = inp.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def main(folder: str) -> int:
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # nothing else may write into the answer stream
    try:
        eng = Engine(folder)
    except Exception as e:
        _send(out, {'error': f'{type(e).__name__}: {e}'})
        return 1
    _send(out, {'lines': []})
    while True:
        try:
            w, h = struct.unpack('<II', _read(inp, 8))
            if w == 0:
                return 0
            data = _read(inp, w * h * 4)
        except EOFError:
            return 0
        try:
            _send(out, {'lines': eng.run(w, h, data)})
        except Exception as e:
            _send(out, {'error': f'{type(e).__name__}: {e}'})


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
