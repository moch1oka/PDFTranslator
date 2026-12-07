"""Quality checker registry and base (new module type, spec 2.7).

A checker reads the project and returns ``BlockPatch`` proposals plus a report; patches are
applied only through :class:`pdftranslator.utils.project_patcher.ProjectPatcher`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from pdftranslator.utils.project_patcher import BlockPatch
from pdftranslator.utils.registry import Registry

from ..base import BaseModule, LOGGER
from ..exceptions import ModuleRunError

QUALITYCHECKERS = Registry('qualitycheckers')


def register_qualitychecker(name: str):
    def deco(cls):
        cls._registry_key = name
        QUALITYCHECKERS.register_module(name)(cls)
        return cls
    return deco


@dataclass
class QCResult:
    patches: List[BlockPatch] = field(default_factory=list)
    report: List[str] = field(default_factory=list)


class QualityCheckerBase(BaseModule):
    def check(self, proj, pages: List[int], stop_event=None) -> QCResult:
        self.set_stop_event(stop_event)
        if not self.all_model_loaded():
            self.load_model()
        try:
            return self._check(proj, pages)
        except ModuleRunError:
            raise
        except Exception as e:
            raise ModuleRunError(f'{self.name}: {e}') from e

    def _check(self, proj, pages: List[int]) -> QCResult:
        raise NotImplementedError
