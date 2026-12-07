from .base import OCRBase, register_OCR


@register_OCR('none_ocr')
class NoneOCR(OCRBase):
    """Keeps whatever text the detector provided (PDF text layer / MinerU)."""
    params = {'description': 'Do not OCR; keep text from the detector.'}

    def ocr_img(self, img) -> str:
        return ''

    def ocr_page(self, proj, page_idx, blocks, stop_event=None) -> None:
        return None
