"""Worker threads for the pipeline (BT ``ui/module_manager.py``).

All model loading, network calls, PDF rendering and file IO run here, never on the Qt main
thread. One ``Pipeline`` (and its ``ModuleCache``) lives as long as the project, so loaded
models are reused across runs like BT.
"""
from __future__ import annotations

from typing import List, Optional

from qtpy.QtCore import QThread, Signal

from pdftranslator.pipeline import ModuleCache, Pipeline, RunOptions
from pdftranslator.utils.logger import logger as LOGGER


class _Worker(QThread):
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pipeline: Optional[Pipeline] = None

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()


class PipelineThread(_Worker):
    """RUN / CONTINUE over a page range."""
    progress = Signal(int, str, int, int)    # page, step, done, total
    page_finished = Signal(int)
    finished_run = Signal(dict)

    def setup(self, pipeline: Pipeline, opts: RunOptions) -> None:
        self.pipeline, self.opts = pipeline, opts
        pipeline.on_progress = self.progress.emit
        pipeline.on_page_done = self.page_finished.emit

    def run(self) -> None:
        try:
            res = self.pipeline.run(self.opts)
        except Exception as e:
            LOGGER.exception('pipeline failed')
            self.failed.emit(f'{type(e).__name__}: {e}')
            return
        self.finished_run.emit(res)


class RenderThread(_Worker):
    progress = Signal(int)   # page index just rendered
    rendered = Signal(str)

    def setup(self, pipeline: Pipeline, out_path: str, pages: Optional[List[int]] = None) -> None:
        self.pipeline, self.out_path, self.pages = pipeline, out_path, pages

    def run(self) -> None:
        try:
            self.pipeline.stop_event.clear()
            out = self.pipeline.render(self.out_path, self.pages, progress=self.progress.emit)
        except Exception as e:
            LOGGER.exception('render failed')
            self.failed.emit(f'{type(e).__name__}: {e}')
            return
        self.rendered.emit(out)


class QCThread(_Worker):
    checked = Signal(dict)

    def setup(self, pipeline: Pipeline, pages: List[int]) -> None:
        self.pipeline, self.pages = pipeline, pages

    def run(self) -> None:
        try:
            self.pipeline.stop_event.clear()
            res = self.pipeline.run_qc(self.pages, apply=True)
        except Exception as e:
            LOGGER.exception('quality check failed')
            self.failed.emit(f'{type(e).__name__}: {e}')
            return
        self.checked.emit(res)


class ModuleManager:
    """Owns the long-lived pipeline and its worker threads."""

    def __init__(self):
        self.modules = ModuleCache()
        self.pipeline: Optional[Pipeline] = None
        self.run_thread = PipelineThread()
        self.render_thread = RenderThread()
        self.qc_thread = QCThread()

    def set_project(self, proj) -> None:
        self.stop_all(wait=True)
        self.pipeline = Pipeline(proj, self.modules)

    def busy(self) -> bool:
        return any(t.isRunning() for t in (self.run_thread, self.render_thread, self.qc_thread))

    def run(self, opts: RunOptions) -> None:
        self.run_thread.setup(self.pipeline, opts)
        self.run_thread.start()

    def render(self, out_path: str, pages=None) -> None:
        self.render_thread.setup(self.pipeline, out_path, pages)
        self.render_thread.start()

    def quality_check(self, pages: List[int]) -> None:
        self.qc_thread.setup(self.pipeline, pages)
        self.qc_thread.start()

    def free_vram(self) -> int:
        """Unload the models of every module (not while a job runs)."""
        if self.busy():
            return -1
        return self.modules.unload_all()

    def stop_all(self, wait: bool = False) -> None:
        for t in (self.run_thread, self.render_thread, self.qc_thread):
            if t.isRunning():
                t.stop()
                if wait:
                    t.wait(30000)
