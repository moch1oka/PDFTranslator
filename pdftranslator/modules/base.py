"""Shared module base (ported from BallonsTranslator ``modules/base.py``).

Kept contracts:
- class attributes ``params`` / ``dependencies`` / ``download_file_list`` / ``_load_model_keys``;
- hooks ``_load_model``, ``updateParam`` (call super first), ``flush``;
- ``load_model`` under a global lock, ``unload_model``, ``all_model_loaded``;
- ``patch_module_params`` / ``merge_config_module_params`` rebuild param metadata from code
  on every start so the config only has to persist values.
Change vs BT: params are deep-copied per instance (BT mutates the class-level dict).
"""
import gc
import importlib.util
import os
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List

from pdftranslator.utils import shared
from pdftranslator.utils.lock import aquire_model_loading_lock, release_model_loading_lock
from pdftranslator.utils.logger import logger as LOGGER

GPUINTENSIVE_SET = {'cuda', 'mps', 'xpu', 'privateuseone'}


def patch_module_params(cfg_param: Dict, module_params: Dict, module_name: str = '') -> Dict:
    """Make saved ``cfg_param`` follow the keys/types declared by ``module_params``."""
    for ck in list(cfg_param.keys()):
        if ck not in module_params and not ck.startswith('__'):
            LOGGER.warning(f'Found invalid {module_name} config: {ck}')
            cfg_param.pop(ck)
    for mk, mparam in module_params.items():
        if mk not in cfg_param:
            cfg_param[mk] = deepcopy(mparam)
            continue
        cparam = cfg_param[mk]
        if isinstance(mparam, dict):
            mparam = deepcopy(mparam)
            tgt_type = mparam.get('data_type', type(mparam['value']))
            v = cparam['value'] if isinstance(cparam, dict) and 'value' in cparam else cparam
            if isinstance(tgt_type, type) and not isinstance(v, tgt_type):
                try:
                    v = tgt_type(v)
                except Exception:
                    LOGGER.warning(f'Invalid param value {v!r} for {module_name}.{mk}; using default.')
                    v = mparam['value']
            mparam['value'] = v
            cfg_param[mk] = mparam
        else:
            if isinstance(cparam, dict) and 'value' in cparam:
                cparam = cparam['value']
            try:
                cfg_param[mk] = type(mparam)(cparam)
            except Exception:
                cfg_param[mk] = mparam
    ordered = {k: cfg_param[k] for k in module_params.keys()}
    cfg_param.clear()
    cfg_param.update(ordered)
    cfg_param['__param_patched'] = True
    return cfg_param


def merge_config_module_params(config_params: Dict, module_keys: List[str], get_module: Callable) -> Dict:
    """Merge saved config with module defaults from classes or lazy specs."""
    for module_key in module_keys:
        module = get_module(module_key)
        if hasattr(module, 'params_copy'):
            module_params = module.params_copy()
        else:
            module_params = deepcopy(getattr(module, 'params', None))
        if module_params is None:
            continue
        standardize_module_params(module_params)
        if config_params.get(module_key) is None:
            config_params[module_key] = module_params
        else:
            patch_module_params(config_params[module_key], module_params, module_key)
    return config_params


def standardize_module_params(params: Dict) -> None:
    if params is None:
        return
    for k, v in list(params.items()):
        if k.startswith('__'):
            continue
        if not isinstance(v, dict) and k != 'description':
            v = {'value': v}
        if isinstance(v, dict) and 'value' in v and 'data_type' not in v:
            v['data_type'] = type(v['value'])
        params[k] = v


class BaseModule:
    """Base class for lazily loaded module implementations.

    >>> class DemoModule(BaseModule):
    ...     _load_model_keys = {'model'}
    ...     def _load_model(self):
    ...         self.model = object()
    >>> demo = DemoModule()
    >>> demo.all_model_loaded()
    False
    >>> demo.load_model(); demo.all_model_loaded()
    True
    """

    params: Dict = None
    logger = LOGGER
    download_file_list: List = None
    dependencies: List[str] = []
    _load_model_keys: set = None

    def __init__(self, **params) -> None:
        # Per-instance copy: BT shares the class dict between class, instance and config.
        self.params = deepcopy(type(self).params)
        standardize_module_params(self.params)
        if self.params is not None and params and '__param_patched' not in params:
            params = patch_module_params(dict(params), self.params, type(self).__name__)
        if params:
            if self.params is None:
                self.params = deepcopy(params)
            else:
                for k, v in params.items():
                    if k in self.params and isinstance(self.params[k], dict) and isinstance(v, dict):
                        self.params[k] = deepcopy(v)
                    elif k in self.params:
                        self.set_param_value(k, v)
        self.name = getattr(type(self), '_registry_key', type(self).__name__)

    def get_param_value(self, param_key: str):
        assert self.params is not None and param_key in self.params, param_key
        p = self.params[param_key]
        return p['value'] if isinstance(p, dict) else p

    def set_param_value(self, param_key: str, param_value, convert_dtype=True):
        assert self.params is not None and param_key in self.params, param_key
        p = self.params[param_key]
        if isinstance(p, dict):
            if convert_dtype:
                try:
                    val_type = p.get('data_type', type(p['value']))
                    param_value = val_type(param_value)
                except Exception:
                    self.logger.warning(f'Invalid param value {param_value!r} for {param_key}')
            p['value'] = param_value
        else:
            self.params[param_key] = param_value

    def updateParam(self, param_key: str, param_content):
        self.set_param_value(param_key, param_content)

    def unload_model(self, empty_cache=False) -> bool:
        deleted = False
        for k in self._load_model_keys or ():
            if getattr(self, k, None) is not None:
                setattr(self, k, None)
                deleted = True
        if empty_cache and deleted:
            gc.collect()
        return deleted

    # model files listed in ``download_file_list`` are fetched before ``_load_model`` (modules
    # that pick one entry by device keep this False and call ``ensure_files`` themselves)
    download_on_load: bool = False

    def prepare(self) -> None:
        """Install missing ``dependencies`` (Settings > General > auto install) and download
        model files, as BT does when a module is first used. Runs once per instance."""
        if getattr(self, '_prepared', False):
            return
        deps = list(type(self).dependencies or [])
        if deps:
            from pdftranslator.utils.package_installer import ensure_requirements
            ensure_requirements(self.name, deps)
        if self.download_on_load and self.download_file_list:
            from pdftranslator.utils.model_download import ModelDownloadError, ensure_files
            from .exceptions import ModuleRunError
            try:
                ensure_files(self.download_file_list)
            except ModelDownloadError as e:
                raise ModuleRunError(f'{self.name}: {e}') from e
        self._prepared = True

    def load_model(self):
        aquire_model_loading_lock()
        try:
            self.prepare()
            self._load_model()
        finally:
            release_model_loading_lock()

    def _load_model(self):
        return

    def all_model_loaded(self) -> bool:
        if self._load_model_keys is None:
            return True
        return all(getattr(self, k, None) is not None for k in self._load_model_keys)

    def flush(self, param_key: str):
        return None

    @property
    def debug_mode(self) -> bool:
        return shared.DEBUG

    def set_stop_event(self, stop_event) -> None:
        self._stop_event = stop_event

    def stop_requested(self) -> bool:
        ev = getattr(self, '_stop_event', None)
        return ev is not None and ev.is_set()


DEFAULT_DEVICE = 'cpu'


def torch_available() -> bool:
    try:
        return importlib.util.find_spec('torch') is not None
    except Exception:
        return False


TORCH_INSTALL_HINT = ('pip install torch --index-url https://download.pytorch.org/whl/cpu '
                      '(or the CUDA build from pytorch.org)')


def require_packages(module_name: str, packages: List[str], hint: str = '') -> None:
    """Raise a clear ``ModuleRunError`` when optional packages are missing (BT AGENTS:
    optional integrations fail gracefully with a setup message).

    >>> require_packages('demo', ['os'])
    >>> try:
    ...     require_packages('demo', ['no_such_pkg_xyz'], 'pip install xyz')
    ... except Exception as e:
    ...     print(type(e).__name__, 'no_such_pkg_xyz' in str(e))
    ModuleRunError True
    """
    from .exceptions import ModuleRunError
    missing = []
    for p in packages:
        try:
            if importlib.util.find_spec(p) is None:
                missing.append(p)
        except Exception:
            missing.append(p)
    if missing:
        msg = f'{module_name} needs the Python package(s): {", ".join(missing)}.'
        raise ModuleRunError(msg + (f' Install: {hint}' if hint else f' Install: pip install {" ".join(missing)}'))


def DEVICE_SELECTOR() -> Dict:
    """Device param; GPU entries only appear when torch is importable (probed lazily)."""
    options = ['cpu']
    if torch_available():
        try:
            import torch
            if torch.cuda.is_available():
                options.append('cuda')
        except Exception:
            pass
    return {'type': 'selector', 'options': options, 'value': options[-1]}


MODULE_ROOT = Path(__file__).resolve().parent
CUSTOM_MODULE_ROOT = Path(shared.PROGRAM_PATH) / 'custom_modules'
MODULE_SCRIPTS = {
    'textdetector': {'module_dir': str(MODULE_ROOT / 'textdetector'), 'module_package': 'pdftranslator.modules.textdetector', 'module_pattern': r'detector_(.*?)\.py$'},
    'ocr': {'module_dir': str(MODULE_ROOT / 'ocr'), 'module_package': 'pdftranslator.modules.ocr', 'module_pattern': r'ocr_(.*?)\.py$'},
    'inpainter': {'module_dir': str(MODULE_ROOT / 'inpaint'), 'module_package': 'pdftranslator.modules.inpaint', 'module_pattern': r'inpaint_(.*?)\.py$'},
    'translator': {'module_dir': str(MODULE_ROOT / 'translators'), 'module_package': 'pdftranslator.modules.translators', 'module_pattern': r'trans_(.*?)\.py$'},
    'qualitychecker': {'module_dir': str(MODULE_ROOT / 'qualitychecker'), 'module_package': 'pdftranslator.modules.qualitychecker', 'module_pattern': r'qc_(.*?)\.py$'},
}
