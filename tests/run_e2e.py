"""End-to-end headless run on the generated test PDFs (doc 02 §test plan).

Usage: python -X utf8 tests/run_e2e.py [--translator copy_source|google] [--ocr windows_ocr|none_ocr]
       [--detector ctd] [--inpainter lama_mpe] [--mineru http://127.0.0.1:8000 --tier basic] [--only t1]
Writes <name>.pdftrans.json, <name>.pdftrans/ and <name>.vi.pdf next to each test PDF in a
scratch copy directory (tests/out) so tests/data stays clean.
"""
import argparse
import os
import os.path as osp
import shutil
import sys
import time

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)

from pdftranslator.pipeline import Pipeline, RunOptions  # noqa: E402
from pdftranslator.utils.config import pcfg  # noqa: E402
from pdftranslator.utils.proj_pdftrans import ProjPdfTrans  # noqa: E402

# (file, detector per pass) — text-layer pages use pdftextlayer, then a raster pass on images
CASES = {
    't1_hardsub_plain.pdf': ['opencv_text'],
    't2_hardsub_hidden.pdf': ['pdftextlayer', 'opencv_text'],
    't3_softsub_bigimage.pdf': ['pdftextlayer'],
    't4_multi_images.pdf': ['pdftextlayer'],
    't5_vertical.pdf': ['pdftextlayer'],
    't6_align.pdf': ['pdftextlayer'],
    't7_fit.pdf': ['pdftextlayer'],
    't8_shared_xref.pdf': ['pdftextlayer', 'opencv_text'],
    't9_rotated.pdf': ['pdftextlayer', 'opencv_text'],
    't10_rotated_upright.pdf': ['pdftextlayer', 'opencv_text'],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--translator', default='copy_source')
    ap.add_argument('--ocr', default='windows_ocr')
    ap.add_argument('--only', default='')
    ap.add_argument('--mineru', default='', help='MinerU API URL: use the mineru detector for every case')
    ap.add_argument('--tier', default='')
    ap.add_argument('--detector', default='', help='raster detector instead of opencv_text (e.g. ctd)')
    ap.add_argument('--inpainter', default='opencv-tela')
    ap.add_argument('--out', default='out', help='output folder under tests/')
    a = ap.parse_args()
    if a.mineru:
        p = pcfg.module.get_params('textdetector').setdefault('mineru', {})
        p.update({'api_url': a.mineru, 'endpoint_type': 'auto', 'backend': a.tier, 'use_cache': True})
    src_dir = osp.join(ROOT, 'tests', 'data')
    if not all(osp.exists(osp.join(src_dir, n)) for n in CASES):  # generated, not in the repository
        import subprocess
        subprocess.check_call([sys.executable, osp.join(ROOT, 'tests', 'gen_test_pdfs.py'), src_dir])
    out_dir = osp.join(ROOT, 'tests', a.out)
    os.makedirs(out_dir, exist_ok=True)
    pcfg.module.ocr = a.ocr
    pcfg.module.translator = a.translator
    pcfg.module.inpainter = a.inpainter
    summary = []
    for name, dets in CASES.items():
        if a.only and a.only not in name:
            continue
        dst = osp.join(out_dir, name)
        shutil.copyfile(osp.join(src_dir, name), dst)
        stem = osp.splitext(dst)[0]
        for p in (stem + '.pdftrans.json',):
            if osp.exists(p):
                os.remove(p)
        if osp.isdir(stem + '.pdftrans'):
            shutil.rmtree(stem + '.pdftrans')
        t0 = time.time()
        proj = ProjPdfTrans().load(dst)
        pipe = Pipeline(proj)
        errs = []
        if a.mineru:
            dets = ['mineru']
        elif a.detector:
            dets = [a.detector if d == 'opencv_text' else d for d in dets]
        for k, det in enumerate(dets):
            pcfg.module.textdetector = det
            opts = RunOptions(keep_existing_blocks=True)
            if k < len(dets) - 1:  # earlier passes: detection only
                opts.steps = {'detect': True, 'ocr': False, 'inpaint': False, 'translate': False, 'fit': False}
            r = pipe.run(opts)
            errs += r['errors']
        qc = pipe.run_qc(proj.page_keys())
        out = pipe.render()
        nb = sum(len(proj.page(i).blocks) for i in proj.page_keys())
        srcs = {}
        caut = 0
        for i in proj.page_keys():
            for b in proj.page(i).blocks:
                srcs[b.source] = srcs.get(b.source, 0) + 1
                caut += bool(b.caution)
        summary.append(f'{name}: {nb} blocks {srcs}, caution {caut}, errors {errs}, qc "{qc["report"][0]}", '
                       f'{time.time() - t0:.1f}s -> {osp.basename(out)}')
        proj.doc.close()
    print('\n'.join(summary))


if __name__ == '__main__':
    main()
