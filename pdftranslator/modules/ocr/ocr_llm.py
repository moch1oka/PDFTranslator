"""Vision-LLM OCR (simplified port of BT ``ocr_llm.py``): one request per crop.
Unlike BT, line breaks in the reply are kept (one source line per output line), and with
``inline_styles`` the model marks bold / italic / underline / colour / super- and subscripts
in markdown, which the typesetter reproduces (utils/richtext.py).
``provider``: OpenAI, Gemini, OpenRouter, DeepSeek, LM Studio, Ollama or Codex (ChatGPT
sign-in) from Settings > LLM providers, or Custom (the URL / key below)."""
from pdftranslator.modules.llm_chat import image_part, make_client, text_part

from .base import OCRBase, register_OCR

PROMPT = ('Transcribe the text in this image exactly. Keep the original line breaks. '
          'Output only the text, nothing else. If there is no text, output nothing.')
STYLE_PROMPT = (' Mark text styles only where they differ from the surrounding text: **bold**, *italic*, '
                '<u>underlined</u>, ~~struck through~~, <span style="color:#rrggbb">coloured</span> '
                '(not for black or dark grey), superscript as ^x^ and subscript as ~x~. '
                'Do not add headings, lists, code blocks or any other markdown.')


@register_OCR('llm_ocr')
class LLMOCR(OCRBase):
    line_level = True
    params = {
        'provider': {'type': 'selector', 'value': 'Custom', 'display_name': 'Provider',
                     'options': ['Custom', 'OpenAI', 'Gemini', 'OpenRouter', 'DeepSeek', 'LM Studio', 'Ollama', 'Codex'],
                     'description': 'Custom: the API URL / key below. Other providers use the key set once in '
                                    'Settings > LLM providers (Codex: ChatGPT sign-in).'},
        'model': {'type': 'editor', 'value': '', 'display_name': 'Model (vision; empty = provider default)'},
        'api_url': {'type': 'editor', 'value': 'https://api.openai.com/v1', 'display_name': 'API URL (Custom)'},
        'api_key': {'type': 'secret', 'value': '', 'display_name': 'API key (Custom)'},
        'detail': {'type': 'selector', 'options': ['auto', 'low', 'high'], 'value': 'auto',
                   'display_name': 'Vision detail level'},
        'inline_styles': {'type': 'checkbox', 'value': True,
                          'display_name': 'Read bold / italic / underline / colour (markdown)'},
        'description': 'OCR with a vision LLM.',
    }

    def returns_markdown(self) -> bool:
        return bool(self.get_param_value('inline_styles'))

    def _client(self):
        return make_client(self.get_param_value('provider'), str(self.get_param_value('model') or '').strip(),
                           self.get_param_value('api_url'), self.get_param_value('api_key'), kind='vision')

    def ocr_img(self, img) -> str:
        prompt = PROMPT + (STYLE_PROMPT if self.returns_markdown() else '')
        part = image_part(img)
        detail = self.get_param_value('detail')
        if detail in ('low', 'high'):
            part['image_url']['detail'] = detail
        msgs = [{'role': 'user', 'content': [text_part(prompt), part]}]
        return self._client().chat(msgs, stop_event=getattr(self, '_stop_event', None))
