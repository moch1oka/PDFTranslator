"""Lazy module registration (simplified port of BallonsTranslator ``modules/lazy_registry.py``).

At startup every ``detector_*/ocr_*/inpaint_*/trans_*/qc_*.py`` file is parsed with ``ast``
(never imported). Each class decorated with ``@register_xxx('key')`` becomes a
``ModuleSpec`` carrying its literal ``params`` / ``dependencies`` so the config UI works
without importing heavy dependencies. The real class is imported on ``resolve_module``.

``params`` must therefore be a literal dict; the only allowed call inside it is
``DEVICE_SELECTOR()``. Anything else makes the spec fall back to importing the module
when its params are first needed.
"""
from __future__ import annotations

import ast
import os
import re
from typing import Dict, Optional

from pdftranslator.utils.logger import logger as LOGGER
from pdftranslator.utils.registry import ModuleSpec, Registry

from .base import CUSTOM_MODULE_ROOT, DEVICE_SELECTOR, MODULE_SCRIPTS

_SAFE_CALLS = {'DEVICE_SELECTOR': DEVICE_SELECTOR}


class _SafeEval(ast.NodeTransformer):
    def __init__(self):
        self.ok = True

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_CALLS and not node.args:
            value = _SAFE_CALLS[node.func.id]()
            return ast.parse(repr(value), mode='eval').body
        self.ok = False
        return node


def _literal(node: ast.AST):
    tr = _SafeEval()
    node = tr.visit(node)
    if not tr.ok:
        raise ValueError('non-literal')
    return ast.literal_eval(node)


def _decorator_key(dec: ast.AST) -> Optional[str]:
    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id.startswith('register_'):
        if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
            return dec.args[0].value
    return None


def scan_module_file(path: str, import_path: str, module_type: str):
    """Yield ``ModuleSpec`` for every registered class in ``path`` (no import)."""
    try:
        with open(path, 'r', encoding='utf8') as f:
            tree = ast.parse(f.read(), filename=path)
    except Exception as e:
        LOGGER.warning(f'Cannot parse module file {path}: {e}')
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        keys = [k for k in (_decorator_key(d) for d in node.decorator_list) if k]
        if not keys:
            continue
        attrs: Dict = {}
        params_ok = True
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if name in ('params', 'dependencies', 'download_file_list'):
                    try:
                        attrs[name] = _literal(stmt.value)
                    except Exception:
                        if name == 'params':
                            params_ok = False
        for key in keys:
            spec = ModuleSpec(
                key=key,
                import_path=import_path,
                class_name=node.name,
                module_type=module_type,
                params=attrs.get('params') if params_ok else None,
                download_file_list=attrs.get('download_file_list'),
                dependencies=list(attrs.get('dependencies', []) or []),
            )
            spec.params_need_import = not params_ok
            yield spec


def init_lazy_module_registries(registries: Dict[str, Registry], target_modules=None) -> None:
    targets = target_modules or list(MODULE_SCRIPTS.keys())
    if isinstance(targets, str):
        targets = [targets]
    for module_type in targets:
        cfg = MODULE_SCRIPTS[module_type]
        registry = registries[module_type]
        pattern = re.compile(cfg['module_pattern'])
        roots = [(cfg['module_dir'], cfg['module_package'])]
        if CUSTOM_MODULE_ROOT.is_dir():
            roots.append((str(CUSTOM_MODULE_ROOT), 'custom_modules'))
        for module_dir, package in roots:
            if not os.path.isdir(module_dir):
                continue
            for filename in sorted(os.listdir(module_dir)):
                if not pattern.match(filename):
                    continue
                import_path = f'{package}.{filename[:-3]}'
                for spec in scan_module_file(os.path.join(module_dir, filename), import_path, module_type):
                    try:
                        registry.register_lazy_module(spec)
                    except KeyError as e:
                        LOGGER.warning(str(e))
