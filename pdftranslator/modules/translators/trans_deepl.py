"""DeepL official API (port of BT ``trans_deepl.py``, ``deepl`` package)."""
from typing import List

from .base import BaseTranslator, ProviderError, register_translator, require_param

FORMALITY_LANGS = {'de', 'fr', 'it', 'es', 'nl', 'pl', 'pt', 'pt-br', 'ru', 'ja'}


@register_translator('deepl')
class DeeplTranslator(BaseTranslator):
    dependencies = ['deepl>=1.16.0']
    params = {
        'api_key': {'type': 'secret', 'value': '', 'display_name': 'API Key'},
        'delay': 0.0,
        'formality': {'type': 'selector', 'options': ['less', 'more', 'default', 'prefer_more', 'prefer_less'],
                      'value': 'default', 'display_name': 'Formality'},
        'context': {'type': 'editor', 'value': '', 'display_name': 'Context'},
        'preserve_formatting': {'type': 'selector', 'options': ['enabled', 'disabled'], 'value': 'disabled',
                                'display_name': 'Preserve Formatting'},
        'description': 'DeepL API (free or pro key).',
    }

    def _setup_translator(self):
        self.lang_map.update({
            '简体中文': 'zh', '繁體中文': 'zh-hant', '日本語': 'ja', 'English': 'EN-US', 'Français': 'fr', 'Deutsch': 'de',
            'Italiano': 'it', 'Português': 'pt-pt', 'Brazilian Portuguese': 'pt-br', 'русский язык': 'ru',
            'Español': 'es', 'български език': 'bg', 'Český Jazyk': 'cs', 'Dansk': 'da', 'Ελληνικά': 'el',
            'Eesti': 'et', 'Suomi': 'fi', 'Magyar': 'hu', 'Lietuvių': 'lt', 'latviešu': 'lv', 'Nederlands': 'nl',
            'Polski': 'pl', 'Română': 'ro', 'Slovenčina': 'sk', 'Slovenščina': 'sl', 'Svenska': 'sv',
            'Indonesia': 'id', 'украї́нська мо́ва': 'uk', '한국어': 'ko', 'Arabic': 'ar', 'Tiếng Việt': 'vi',
            'Türk dili': 'tr'})

    def _translate(self, src_list: List[str]) -> List[str]:
        import deepl
        key = require_param(self, 'api_key', 'DeepL API key')
        src = self.lang_map[self.lang_source]
        tgt = self.lang_map[self.lang_target]
        src = src.split('-')[0].upper() if src.upper().startswith(('EN', 'PT', 'ZH')) else src
        kw = {'context': self.get_param_value('context') or None,
              'preserve_formatting': self.get_param_value('preserve_formatting') == 'enabled'}
        if tgt in FORMALITY_LANGS:
            kw['formality'] = self.get_param_value('formality')
        try:
            res = deepl.Translator(key).translate_text(src_list, source_lang=src, target_lang=tgt, **kw)
        except deepl.DeepLException as e:
            raise ProviderError(f'DeepL: {e}') from e
        return [r.text for r in res]
