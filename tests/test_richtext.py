"""Inline styles (OCR markdown -> translator -> fit -> PDF): utils/richtext.py and its users."""
import os

import pymupdf as fitz

from pdftranslator.modules.translators.base import BaseTranslator
from pdftranslator.pdf.renderer import render_pdf
from pdftranslator.pipeline import fit_page_blocks
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans
from pdftranslator.utils.richtext import from_html, parse_markdown, to_html, to_markdown, to_plain
from pdftranslator.utils.textblock import LineInfo, PdfTextBlock

SRC = ['The **left ventricle** is *enlarged*,', 'see <u>Fig. 2</u> and H~2~O.']


def _block(source='pdf_text'):
    lines = [LineInfo(bbox=[30, 30 + 16 * i, 390, 43 + 16 * i], baseline=40 + 16 * i) for i in range(len(SRC))]
    b = PdfTextBlock([30, 30, 390, 59], source=source, font_size=11, line_spacing=1.45, lines=lines)
    b.set_styled_lines([parse_markdown(s) for s in SRC])
    return b


class _Echo(BaseTranslator):
    """Returns its input with words replaced, keeping the markup (as Google / an LLM do)."""
    name = 'echo'

    def __init__(self, fmt):
        self.markup_format = fmt
        self.seen = []
        super().__init__('English', 'Tiếng Việt')

    def _translate(self, src_list):
        self.seen.extend(str(s) for s in src_list)
        rep = {'The': 'Tâm', 'left': 'thất', 'ventricle': 'trái', 'is': 'bị', 'enlarged': 'giãn', 'see': 'xem',
               'Fig.': 'Hình', 'and': 'và'}
        out = []
        for s in src_list:
            for k, v in rep.items():
                s = s.replace(k, v)
            out.append(s)
        return out


def test_lines_keep_plain_text_and_styles():
    b = _block()
    assert b.text == ['The left ventricle is enlarged,', 'see Fig. 2 and H2O.']
    assert b.has_styles()
    assert to_markdown(b.translation_input_spans()) == 'The **left ventricle** is *enlarged*, see <u>Fig. 2</u> and H~2~O.'
    d = PdfTextBlock.from_dict(b.to_dict())
    assert d.lines[0].styles == b.lines[0].styles


def test_html_translator_keeps_styles():
    b = _block()
    tr = _Echo('html')
    tr.translate_blocks([b])
    assert '<b>' in tr.seen[0] and 'translate="no"' in tr.seen[0]
    assert b.markup == 'md'
    assert b.translation == 'Tâm **thất trái** bị *giãn*, xem <u>Hình 2</u> và H~2~O.'
    assert b.plain_translation == 'Tâm thất trái bị giãn, xem Hình 2 và H2O.'


def test_markdown_translator_keeps_styles():
    b = _block()
    _Echo('markdown').translate_blocks([b])
    assert b.markup == 'md' and '**thất trái**' in b.translation


def test_plain_translator_drops_mixed_styles():
    b = _block()
    tr = _Echo(None)
    tr.translate_blocks([b])
    assert '<' not in tr.seen[0] and '*' not in tr.seen[0]
    assert b.markup == '' and b.translation == 'Tâm thất trái bị giãn, xem Hình 2 và H2O.'


def test_uniform_bold_becomes_block_style():
    lines = [LineInfo(bbox=[0, 0, 100, 12]), LineInfo(bbox=[0, 14, 100, 26])]
    b = PdfTextBlock([0, 0, 100, 26], lines=lines)
    b.set_styled_lines([parse_markdown('**Unit 4**'), parse_markdown('**Past simple**')])
    assert b.bold and not b.has_styles()


def test_html_roundtrip_with_google_spacing():
    h, ph = to_html(parse_markdown('a **b** c'))
    assert str(h) == 'a <b>b</b> c'
    assert to_markdown(from_html('x <b>y</b> , z', ph)) == 'x **y**, z'


def test_render_uses_style_fonts(tmp_path):
    pdf = str(tmp_path / 'p.pdf')
    doc = fitz.open()
    pg = doc.new_page(width=420, height=200)
    for i, s in enumerate(SRC):
        pg.insert_text((30, 40 + 16 * i), to_plain(parse_markdown(s)), fontsize=11)
    doc.save(pdf)
    doc.close()
    proj = ProjPdfTrans().load(pdf)
    b = _block()
    b.translation, b.markup = 'Tâm **thất trái** bị *giãn*, <span style="color:#c00000">đỏ</span> H~2~O.', 'md'
    proj.page(0).blocks = [b]
    fit_page_blocks(proj, 0)
    out = str(tmp_path / 'p.vi.pdf')
    render_pdf(proj, out)
    spans = [s for bl in fitz.open(out)[0].get_text('dict')['blocks'] for ln in bl.get('lines', [])
             for s in ln['spans']]
    fonts = {s['text'].replace('\xa0', ' ').strip(): s for s in spans}
    assert 'Bold' in fonts['thất trái']['font']
    assert 'Italic' in fonts['giãn']['font']
    assert fonts['đỏ']['color'] == 0xc00000
    assert fonts['2']['size'] < 11
    assert os.path.getsize(out) > 0
