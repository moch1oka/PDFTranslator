"""Local OCR engines taken from owocr / LunaTranslator: what works without their files."""
import json
import os
import struct
import subprocess
import sys

import pytest

from pdftranslator.modules.exceptions import ModuleRunError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_oneocr_worker_reports_missing_files(tmp_path):
    p = subprocess.run([sys.executable, '-m', 'pdftranslator.modules.ocr.oneocr_worker', str(tmp_path)],
                       input=b'', capture_output=True, cwd=ROOT, timeout=60)
    n = struct.unpack('<I', p.stdout[:4])[0]
    ans = json.loads(p.stdout[4:4 + n])
    assert p.returncode == 1 and 'oneocr.dll' in ans['error']


def test_oneocr_says_what_to_install(monkeypatch, tmp_path):
    from pdftranslator.modules.ocr import ocr_oneocr
    monkeypatch.setattr(ocr_oneocr, 'MODEL_DIR', str(tmp_path / 'none'))
    monkeypatch.setattr(ocr_oneocr.osp, 'expanduser', lambda p: str(tmp_path))
    monkeypatch.setattr(ocr_oneocr, '_snipping_tool_dir', lambda: '')
    with pytest.raises(ModuleRunError, match='Snipping Tool'):
        ocr_oneocr.find_files()


def test_oneocr_copies_from_snipping_tool(monkeypatch, tmp_path):
    from pdftranslator.modules.ocr import ocr_oneocr
    src = tmp_path / 'SnippingTool'
    src.mkdir()
    for f in ocr_oneocr.FILES:
        (src / f).write_bytes(b'x')
    monkeypatch.setattr(ocr_oneocr, 'MODEL_DIR', str(tmp_path / 'models' / 'oneocr'))
    monkeypatch.setattr(ocr_oneocr.osp, 'expanduser', lambda p: str(tmp_path))
    monkeypatch.setattr(ocr_oneocr, '_snipping_tool_dir', lambda: str(src))
    assert ocr_oneocr.find_files() == str(tmp_path / 'models' / 'oneocr')
    assert sorted(os.listdir(tmp_path / 'models' / 'oneocr')) == sorted(ocr_oneocr.FILES)


def test_oneocr_reads_a_line_when_installed():
    """Runs the real engine when Snipping Tool's files are in data/models/oneocr (or installed)."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from pdftranslator.modules.ocr import ocr_oneocr
    try:
        ocr_oneocr.find_files()
    except ModuleRunError:
        pytest.skip('OneOCR files not available')
    font = ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf', 28) if os.path.exists(r'C:\Windows\Fonts\arial.ttf') \
        else ImageFont.load_default()
    im = Image.new('RGB', (520, 44), 'white')
    ImageDraw.Draw(im).text((10, 6), 'Những người biên soạn', font=font, fill='black')
    m = ocr_oneocr.OCROneOCR()
    try:
        m.load_model()
        assert m.ocr_img(np.array(im)) == 'Những người biên soạn'
    finally:
        m.unload_model()
    assert not m.all_model_loaded()


def test_screen_ai_survives_unload_and_reload():
    """Initializing Chrome's Screen AI library twice in one process killed the app (0xC0000409);
    run in a child process so a regression fails the test instead of pytest."""
    from pdftranslator.modules.ocr.ocr_screen_ai import get_binary_name
    from pdftranslator.utils.shared import PROGRAM_PATH
    if not os.path.isfile(os.path.join(PROGRAM_PATH, 'data', 'models', 'screen_ai', 'resources', get_binary_name())):
        pytest.skip('Screen AI files not downloaded')
    code = ('import numpy as np\n'
            'from pdftranslator.modules.ocr.ocr_screen_ai import OCRScreenAI\n'
            'img = np.full((46, 300, 3), 255, np.uint8)\n'
            'a = OCRScreenAI(); a.load_model(); a.ocr_img(img); a.unload_model()\n'
            'a.load_model(); a.ocr_img(img)\n'
            'b = OCRScreenAI(); b.load_model(); b.ocr_img(img)\n'
            'print("ok")\n')
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, cwd=ROOT, timeout=300)
    assert p.returncode == 0 and b'ok' in p.stdout, (p.returncode, p.stderr[-500:])
