"""Rule-based checks (frame for the algorithm scripts that will grow later)."""
from typing import List

from pdftranslator.textfit.fit import block_font_path
from pdftranslator.textfit.metrics import TextMeasure
from pdftranslator.utils.config import pcfg
from pdftranslator.utils.project_patcher import BlockPatch

from .base import QCResult, QualityCheckerBase, register_qualitychecker


@register_qualitychecker('basic')
class BasicChecker(QualityCheckerBase):
    params = {
        'flag_untranslated': {'type': 'checkbox', 'value': True, 'display_name': 'Flag untranslated blocks'},
        'flag_missing_glyph': {'type': 'checkbox', 'value': True, 'display_name': 'Flag glyphs missing in font'},
        'flag_unread': {'type': 'checkbox', 'value': True, 'display_name': 'Flag image boxes OCR could not read'},
        'description': 'Rule-based checks: untranslated blocks, unread image boxes, missing glyphs, caution summary.',
    }

    def _check(self, proj, pages: List[int]) -> QCResult:
        res = QCResult()
        n_caution = 0
        for i in pages:
            if self.stop_requested():
                break
            page = proj.page(i)
            for b in page.blocks:
                if b.caution:
                    n_caution += 1
                if self.get_param_value('flag_untranslated') and b.has_text() and not b.translation.strip() \
                        and not b.keeps_original:
                    res.patches.append(BlockPatch(i, b.id, 'caution', {'code': 'untranslated', 'message': 'Chưa có bản dịch'}, 'untranslated'))
                    res.report.append(f'p{i + 1}: block {b.id} chưa dịch')
                if self.get_param_value('flag_unread') and b.source == 'image' and not b.has_text() \
                        and b.det_model != 'manual' and not b.locked \
                        and not (b.caution and b.caution.get('code') == 'unread'):
                    # neither erased nor translated: text the OCR missed stays in English
                    res.patches.append(BlockPatch(i, b.id, 'caution', {
                        'code': 'unread', 'message': 'OCR không đọc được chữ: ảnh gốc được giữ nguyên. '
                        'Gõ chữ vào box nếu là chữ, xóa box nếu không phải (mũi tên, hình vẽ).'}, 'unread'))
                    res.report.append(f'p{i + 1}: block {b.id} OCR không đọc được')
                if self.get_param_value('flag_missing_glyph') and b.translation.strip():
                    try:
                        miss = TextMeasure(block_font_path(b, pcfg.pdf.default_font_path), b.font_size).missing_glyphs(b.plain_translation)
                    except Exception:
                        miss = []
                    if miss:
                        res.patches.append(BlockPatch(i, b.id, 'caution', {'code': 'font_missing_glyph', 'message': 'Font thiếu glyph: ' + ''.join(miss)}, 'missing glyph'))
                        res.report.append(f'p{i + 1}: block {b.id} font thiếu {"".join(miss)}')
        res.report.insert(0, f'{len(pages)} trang, {n_caution} box đang caution, {len(res.patches)} đề xuất.')
        return res
