from typing import List

from .base import BaseTranslator, register_translator


@register_translator('copy_source')
class TransCopySource(BaseTranslator):
    """Copies the source text (optionally with a prefix). Offline; for testing layout/render."""
    keep_unchanged = False  # its whole point is to re-render the source
    params = {
        'prefix': {'type': 'editor', 'value': '', 'display_name': 'Prefix'},
        'repeat': {'value': 1, 'display_name': 'Repeat text N times (stress the fit step)'},
        'description': 'No translation: copy source text (testing).',
    }

    def _translate(self, src_list: List[str]) -> List[str]:
        p = self.get_param_value('prefix')
        n = max(1, int(self.get_param_value('repeat')))
        return [(p + ' '.join([s] * n)) if s.strip() else '' for s in src_list]
