"""Translate a few sample sentences with a translator using the settings saved by the app
(config/config.json), e.g. after entering an API key in the settings panel.

    python -X utf8 tools/check_translator.py deeplx_api
    python -X utf8 tools/check_translator.py llm --src English --tgt "Tiếng Việt"

Keys are read from the config and never printed.
"""
import argparse
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

SAMPLES = ['Hello world', 'The library opens at nine.', 'Figure 3. Sales by region (2024).']


def main() -> int:
    from pdftranslator.modules import build_module, merge_module_config, valid_module_keys
    from pdftranslator.utils.config import pcfg

    ap = argparse.ArgumentParser()
    ap.add_argument('translator', choices=valid_module_keys('translator'))
    ap.add_argument('--src', default=None, help='source language (default: the one in the config)')
    ap.add_argument('--tgt', default=None, help='target language (default: the one in the config)')
    a = ap.parse_args()
    pcfg.load()
    merge_module_config(pcfg.module)
    src = a.src or pcfg.module.translate_source
    tgt = a.tgt or pcfg.module.translate_target
    params = pcfg.module.get_params('translator').get(a.translator)
    t = build_module('translator', a.translator, params, lang_source=src, lang_target=tgt)
    print(f'{a.translator}: {src} -> {tgt}')
    try:
        for s, r in zip(SAMPLES, t.translate(SAMPLES)):
            print(f'  {s}  ->  {r}')
    except Exception as e:
        print(f'  FAILED: {type(e).__name__}: {e}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
