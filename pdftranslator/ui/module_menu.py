"""BT-style module picker: a flat button showing the selected module; its menu lists the
regular modules, then an "LLM" section with one submenu per provider listing its models
(choosing one selects the LLM module and sets its provider / model), and for the translator
a "Language" submenu with Source / Target. Used in the bottom bar and the Run dialog."""
from __future__ import annotations

from copy import deepcopy
from typing import Optional

from qtpy.QtCore import Signal
from qtpy.QtGui import QAction, QActionGroup
from qtpy.QtWidgets import QMenu, QToolButton

from pdftranslator.modules import get_module_params, valid_module_keys
from pdftranslator.utils.config import pcfg

LLM_KEY = {'ocr': 'llm_ocr', 'translator': 'llm', 'inpainter': 'llm_inpaint'}
LLM_KIND = {'ocr': 'vision', 'translator': 'text', 'inpainter': 'image'}
INPAINT_PROVIDERS = ['OpenAI', 'Gemini', 'OpenRouter', 'Codex']


def module_param(module_type: str, key: str, name: str):
    p = (pcfg.module.get_params(module_type).get(key) or {}).get(name)
    if isinstance(p, dict):
        return p.get('value')
    if p is not None:
        return p
    meta = (get_module_params(module_type, key) or {}).get(name)
    return meta.get('value') if isinstance(meta, dict) else meta


def set_module_param(module_type: str, key: str, name: str, value) -> None:
    params = pcfg.module.get_params(module_type)
    d = params.get(key)
    if d is None:
        d = params[key] = deepcopy(get_module_params(module_type, key) or {})
    p = d.get(name)
    if isinstance(p, dict):
        p['value'] = value
    else:
        meta = deepcopy((get_module_params(module_type, key) or {}).get(name))
        if isinstance(meta, dict):
            meta['value'] = value
            d[name] = meta
        else:
            d[name] = value


def llm_label(module_type: str) -> str:
    """'OpenAI · gpt-4.1-mini' for the selected LLM module, '' otherwise."""
    key = LLM_KEY.get(module_type)
    if not key or pcfg.module.get_selected(module_type) != key:
        return ''
    prov = module_param(module_type, key, 'provider') or 'Custom'
    model = module_param(module_type, key, 'model') or ''
    if not model and prov != 'Custom':
        from pdftranslator.utils.llm_profiles import profile
        p = profile(prov)
        model = p.get('image_model' if module_type == 'inpainter' else 'model', '')
    return f'{prov} · {model}' if model else prov


class ModuleMenuButton(QToolButton):
    changed = Signal(str, str)          # module_type, key
    languages_changed = Signal()

    def __init__(self, module_type: str, parent=None):
        super().__init__(parent)
        self.module_type = module_type
        self.setObjectName('RunPipelineModuleSelector')
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setMenu(QMenu(self))
        self.menu().aboutToShow.connect(self._build)
        self.sync()

    # ---- display ----------------------------------------------------------------------
    def sync(self) -> None:
        key = pcfg.module.get_selected(self.module_type)
        text = llm_label(self.module_type) or key
        if self.module_type == 'translator':
            text += f'  ({pcfg.module.translate_source} → {pcfg.module.translate_target})'
        self.setText(text)
        self.setToolTip(text)

    # ---- menu -------------------------------------------------------------------------
    def _build(self) -> None:
        m: QMenu = self.menu()
        m.clear()
        cur = pcfg.module.get_selected(self.module_type)
        llm_key = LLM_KEY.get(self.module_type)
        grp = QActionGroup(m)
        for k in valid_module_keys(self.module_type):
            if k == llm_key:
                continue
            a = QAction(k, m)
            a.setCheckable(True)
            a.setChecked(k == cur)
            a.triggered.connect(lambda _=False, k=k: self._select(k))
            grp.addAction(a)
            m.addAction(a)
        if llm_key and llm_key in valid_module_keys(self.module_type):
            m.addSection('LLM')
            self._llm_menus(m, cur == llm_key)
        if self.module_type == 'translator':
            m.addSeparator()
            self._language_menu(m)

    def _llm_menus(self, m: QMenu, llm_selected: bool) -> None:
        from pdftranslator.utils.llm_profiles import CUSTOM, PROVIDERS, models_for
        key = LLM_KEY[self.module_type]
        kind = LLM_KIND[self.module_type]
        cur_prov = module_param(self.module_type, key, 'provider') if llm_selected else None
        cur_model = module_param(self.module_type, key, 'model') if llm_selected else None
        provs = INPAINT_PROVIDERS if self.module_type == 'inpainter' else [p for p in PROVIDERS]
        for prov in provs + [CUSTOM]:
            sub = m.addMenu(prov + ('  ✓' if prov == cur_prov else ''))
            models = models_for(prov, kind) if prov != CUSTOM else []
            default = QAction(self.tr('Default model'), sub)
            default.setCheckable(True)
            default.setChecked(prov == cur_prov and not cur_model)
            default.triggered.connect(lambda _=False, p=prov: self._select_llm(p, ''))
            sub.addAction(default)
            for mod in models:
                a = QAction(mod, sub)
                a.setCheckable(True)
                a.setChecked(prov == cur_prov and mod == cur_model)
                a.triggered.connect(lambda _=False, p=prov, mo=mod: self._select_llm(p, mo))
                sub.addAction(a)
            if prov == CUSTOM:
                default.setText(self.tr('Use the URL / key / model of the module settings'))

    def _language_menu(self, m: QMenu) -> None:
        from pdftranslator.modules.translators.base import LANGUAGES
        lang = m.addMenu(self.tr('Language'))
        for title, attr in ((self.tr('Source'), 'translate_source'), (self.tr('Target'), 'translate_target')):
            sub = lang.addMenu(f'{title}: {getattr(pcfg.module, attr)}')
            g = QActionGroup(sub)
            for L in LANGUAGES:
                a = QAction(L, sub)
                a.setCheckable(True)
                a.setChecked(L == getattr(pcfg.module, attr))
                a.triggered.connect(lambda _=False, at=attr, L=L: self._set_lang(at, L))
                g.addAction(a)
                sub.addAction(a)

    # ---- actions ----------------------------------------------------------------------
    def _select(self, key: str) -> None:
        setattr(pcfg.module, self.module_type, key)
        self.sync()
        self.changed.emit(self.module_type, key)

    def _select_llm(self, provider: str, model: str) -> None:
        key = LLM_KEY[self.module_type]
        set_module_param(self.module_type, key, 'provider', provider)
        set_module_param(self.module_type, key, 'model', model)
        self._select(key)

    def _set_lang(self, attr: str, value: str) -> None:
        setattr(pcfg.module, attr, value)
        self.sync()
        self.languages_changed.emit()

    def current_key(self) -> Optional[str]:
        return pcfg.module.get_selected(self.module_type)
