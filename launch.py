"""PDF Translator launcher (BT ``launch.py``).

GUI:       python launch.py [file.pdf]
Headless:  python launch.py --headless --exec_pdfs a.pdf b.pdf [--continue] [--no-render]
           runs the pipeline with the modules/options saved in config/config.json, saves
           <name>.pdftrans.json next to each PDF and renders <name><suffix>.pdf.
"""
import argparse
import os
import os.path as osp
import sys

APP_ROOT = osp.dirname(osp.abspath(__file__))
os.environ.setdefault('PDFTRANS_APP_ROOT', APP_ROOT)
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='PDF Translator')
    from pdftranslator import __version__
    p.add_argument('--version', action='version', version=f'PDF Translator {__version__}')
    p.add_argument('pdf', nargs='?', default='', help='PDF to open')
    p.add_argument('--headless', action='store_true', help='run without UI')
    p.add_argument('--exec_pdfs', nargs='*', default=[], help='PDFs to process in headless mode')
    p.add_argument('--continue', dest='continue_mode', action='store_true', help='skip finished steps')
    p.add_argument('--no-render', dest='render', action='store_false', help='do not write the output PDF')
    p.add_argument('--qc', action='store_true', help='run the selected quality checker after the pipeline')
    p.add_argument('--debug', action='store_true')
    return p.parse_args(argv)


def run_headless(args) -> int:
    from pdftranslator.modules import merge_module_config
    from pdftranslator.pipeline import Pipeline, RunOptions
    from pdftranslator.utils import shared
    from pdftranslator.utils.config import pcfg
    from pdftranslator.utils.logger import logger as LOGGER
    from pdftranslator.utils.proj_pdftrans import ProjPdfTrans
    shared.HEADLESS = True
    merge_module_config(pcfg.module)
    pdfs = list(args.exec_pdfs) + ([args.pdf] if args.pdf else [])
    if not pdfs:
        LOGGER.error('No PDF given (--exec_pdfs a.pdf b.pdf)')
        return 2
    code = 0
    for path in pdfs:
        if not osp.isfile(path):
            LOGGER.error(f'Not found: {path}')
            code = 1
            continue
        proj = ProjPdfTrans().load(path, pcfg.pdf.raster_dpi)
        pipe = Pipeline(proj, on_progress=lambda i, s, d, t: LOGGER.info(f'{osp.basename(path)} page {i + 1}/{proj.page_count}: {s}'))
        res = pipe.run(RunOptions.from_config(continue_mode=args.continue_mode))
        for i, s, w in res.get('warnings', []):
            LOGGER.warning(f'page {i + 1} [{s}]: {w}')
        for i, s, e in res['errors']:
            LOGGER.error(f'page {i + 1} [{s}]: {e}')
            code = 1
        if args.qc:
            qc = pipe.run_qc(proj.page_keys())
            for line in qc['report']:
                LOGGER.info('QC: ' + line)
        proj.save(backup=True, backup_keep=pcfg.project.backup_keep)
        if args.render:
            out = pipe.render()
            LOGGER.info(f'Rendered {out}')
        proj.doc.close()
    return code


def main(argv=None) -> int:
    args = parse_args(argv)
    from pdftranslator.utils import shared
    from pdftranslator.utils.config import pcfg
    shared.DEBUG = args.debug
    pcfg.load()
    from pdftranslator.utils.sysperf import tune_process
    tune_process()
    if args.headless:
        return run_headless(args)

    from qtpy.QtCore import Qt
    from qtpy.QtGui import QFont, QGuiApplication
    from qtpy.QtWidgets import QApplication
    if hasattr(Qt, 'HighDpiScaleFactorRoundingPolicy'):
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setApplicationName('PDF Translator')
    font = QFont(shared.APP_DEFAULT_FONT)
    font.setPointSizeF(9.5)
    app.setFont(font)
    from pdftranslator.ui.mainwindow import MainWindow
    win = MainWindow(app, open_path=args.pdf)
    win.show()
    return app.exec()


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()   # PDF cache workers (spawn) in a frozen build
    sys.exit(main())
