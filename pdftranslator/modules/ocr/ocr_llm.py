"""Vision-LLM OCR (simplified port of BT ``ocr_llm.py``): one request per crop.
Unlike BT, line breaks in the reply are kept (one source line per output line)."""
from pdftranslator.modules.llm_chat import LLMClient, image_part, text_part

from .base import OCRBase, register_OCR

PROMPT = ('Transcribe the text in this image exactly. Keep the original line breaks. '
          'Output only the text, nothing else. If there is no text, output nothing.')


@register_OCR('llm_ocr')
class LLMOCR(OCRBase):
    line_level = True
    params = {
        'api_url': {'type': 'editor', 'value': 'https://api.openai.com/v1', 'display_name': 'API URL (OpenAI-compatible)'},
        'api_key': {'type': 'secret', 'value': '', 'display_name': 'API key'},
        'model': {'type': 'editor', 'value': '', 'display_name': 'Model (vision)'},
        'description': 'OCR with a vision LLM.',
    }

    def _client(self) -> LLMClient:
        return LLMClient(self.get_param_value('api_url'), self.get_param_value('api_key'), self.get_param_value('model'))

    def ocr_img(self, img) -> str:
        msgs = [{'role': 'user', 'content': [text_part(PROMPT), image_part(img)]}]
        return self._client().chat(msgs, stop_event=getattr(self, '_stop_event', None))
