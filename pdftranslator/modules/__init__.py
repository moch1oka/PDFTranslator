"""Module registries. Importing this package registers lightweight ``ModuleSpec`` entries
only; concrete module files are imported when a module is selected (``resolve_module``)."""
from copy import deepcopy
from typing import Dict, Optional

from pdftranslator.utils.registry import ModuleSpec

from .base import BaseModule, LOGGER, merge_config_module_params
from .textdetector.base import TEXTDETECTORS, TextDetectorBase
from .ocr.base import OCR, OCRBase
from .inpaint.base import INPAINTERS, InpainterBase
from .translators.base import TRANSLATORS, BaseTranslator
from .qualitychecker.base import QUALITYCHECKERS, QualityCheckerBase
from .lazy_registry import init_lazy_module_registries

MODULETYPE_TO_REGISTRIES = {
    'textdetector': TEXTDETECTORS,
    'ocr': OCR,
    'inpainter': INPAINTERS,
    'translator': TRANSLATORS,
    'qualitychecker': QUALITYCHECKERS,
}
MODULE_TYPES = list(MODULETYPE_TO_REGISTRIES.keys())

init_lazy_module_registries(MODULETYPE_TO_REGISTRIES)


def valid_module_keys(module_type: str):
    return list(MODULETYPE_TO_REGISTRIES[module_type].module_dict.keys())


def get_module_params(module_type: str, key: str) -> Optional[Dict]:
    """Param metadata for the config UI; imports the module only when its params are not literal."""
    reg = MODULETYPE_TO_REGISTRIES[module_type]
    spec = reg.get_spec(key)
    if spec is None:
        return None
    if spec.params is None and getattr(spec, 'params_need_import', False):
        try:
            cls = reg.resolve_module(key)
            return deepcopy(getattr(cls, 'params', None))
        except Exception as e:
            LOGGER.warning(f'Cannot load params of {module_type}/{key}: {e}')
            return None
    return spec.params_copy()


def merge_module_config(module_cfg) -> None:
    """Rebuild saved module params from code metadata (BT ``merge_config_module_params``)."""
    for mtype in MODULE_TYPES:
        params = module_cfg.get_params(mtype)
        keys = valid_module_keys(mtype)

        class _P:
            def __init__(self, p):
                self._p = p

            def params_copy(self):
                return deepcopy(self._p)

        merge_config_module_params(params, keys, lambda k, t=mtype: _P(get_module_params(t, k)))


def build_module(module_type: str, key: str, params: Optional[Dict] = None, **kwargs):
    cls = MODULETYPE_TO_REGISTRIES[module_type].resolve_module(key)
    if cls is None:
        raise KeyError(f'Unknown {module_type} module: {key}')
    return cls(**(params or {}), **kwargs)
