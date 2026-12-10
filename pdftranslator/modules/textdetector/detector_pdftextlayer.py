"""Detector that only reads the PDF text layer (visible + hidden). Works offline; MinerU
uses the same extraction with its layout boxes (see ``pdf/textlayer.py``)."""
from typing import List

from pdftranslator.pdf.textlayer import blocks_from_text_layer
from pdftranslator.utils.textblock import PdfTextBlock

from .base import DetectResult, TextDetectorBase, register_textdetectors


@register_textdetectors('pdftextlayer')
class PdfTextLayerDetector(TextDetectorBase):
    params = {
        'include_hidden': {'type': 'checkbox', 'value': True, 'display_name': 'Include hidden (OCR) layer'},
        'default_line_spacing': 1.15,
        'description': 'Text boxes from the PDF text layer (no model, offline).',
    }

    def _detect(self, img, proj=None):
        raise NotImplementedError('pdftextlayer works on PDF pages only (detect_page).')

    def detect_page(self, proj, page_idx: int, existing: List[PdfTextBlock], stop_event=None,
                    full_page_raster: bool = False) -> DetectResult:
        page = proj.doc.page(page_idx)
        images = proj.doc.images(page_idx)
        blocks = blocks_from_text_layer(page, page_idx, images, self.name,
                                        float(self.get_param_value('default_line_spacing')),
                                        text_dict=proj.text_dict(page_idx))
        if not self.get_param_value('include_hidden'):
            blocks = [b for b in blocks if b.source != 'pdf_hidden']
        return DetectResult(blocks=blocks)
