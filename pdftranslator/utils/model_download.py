"""Model files for modules with ``download_file_list`` (BT ``utils/download_util.py``, slim).

Entry format, as in BT::

    {'url': 'https://.../file.ckpt', 'files': 'data/models/file.ckpt',
     'sha256_pre_calculated': '<hex>'}

``files`` is relative to the program folder. ``ensure_files`` is called from a module's
``_load_model``: a file that exists with the right hash is used as is; a missing one is
downloaded to ``<file>.part``, hash-checked, then renamed, so an interrupted download never
leaves a broken model behind. Users without network can put the file there by hand.

>>> import tempfile, hashlib
>>> d = tempfile.mkdtemp(); p = os.path.join(d, 'm.bin')
>>> _ = open(p, 'wb').write(b'abc')
>>> ensure_files([{'url': 'http://unused', 'files': p,
...                'sha256_pre_calculated': hashlib.sha256(b'abc').hexdigest()}]) == [p]
True
"""
from __future__ import annotations

import hashlib
import os
import os.path as osp
from typing import Callable, Dict, List, Optional

from . import shared
from .logger import logger as LOGGER


class ModelDownloadError(RuntimeError):
    pass


def _abs(path: str) -> str:
    return path if osp.isabs(path) else osp.join(shared.PROGRAM_PATH, path)


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def _download(url: str, dst: str, sha: Optional[str], progress: Optional[Callable[[int, int], None]]) -> None:
    import requests
    os.makedirs(osp.dirname(dst) or '.', exist_ok=True)
    part = dst + '.part'
    LOGGER.info(f'Downloading {url} -> {dst}')
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            total = int(r.headers.get('content-length') or 0)
            done = 0
            h = hashlib.sha256()
            with open(part, 'wb') as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
                    h.update(b)
                    done += len(b)
                    if progress:
                        progress(done, total)
    except Exception as e:
        if osp.exists(part):
            os.remove(part)
        raise ModelDownloadError(f'Download failed: {url}: {e}. You can download it manually to {dst}.') from e
    if sha and h.hexdigest() != sha.lower():
        os.remove(part)
        raise ModelDownloadError(f'Checksum mismatch for {url} (expected {sha}, got {h.hexdigest()}).')
    os.replace(part, dst)


def ensure_files(file_list: List[Dict], allow_download: bool = True,
                 progress: Optional[Callable[[int, int], None]] = None) -> List[str]:
    """Make sure every model file exists (and matches its sha256). Returns absolute paths."""
    out = []
    for ent in file_list or []:
        path = _abs(ent['files'])
        sha = ent.get('sha256_pre_calculated')
        if osp.exists(path):
            if not sha or file_sha256(path) == sha.lower():
                out.append(path)
                continue
            LOGGER.warning(f'{path}: sha256 mismatch, the file will be downloaded again.')
        if not allow_download:
            raise ModelDownloadError(f'Model file missing: {path}. Download {ent["url"]} to that path.')
        _download(ent['url'], path, sha, progress)
        out.append(path)
    return out
