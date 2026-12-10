"""Model files for modules with ``download_file_list`` (BT ``utils/download_util.py``).

Entry keys, as in BT:

- ``url``: file URL, or a base URL with ``concatenate_url_filename`` 1 (url + file) / 2
  (url + basename);
- ``files``: one name or a list (relative to ``save_dir`` or the program folder);
- ``save_files``: where each file goes when it differs from ``files``;
- ``save_dir``: folder for ``files``;
- ``sha256_pre_calculated``: one hash or a list (None = not checked);
- ``archived_files`` (+ ``archive_sha256_pre_calculated``): the URL is a zip/tar; ``files``
  are paths inside it (a folder is moved as a whole).

``ensure_files`` is called before a module loads its model: files that exist with the right
hash are used as they are (hashes of big files are remembered by size + mtime so a start does
not re-hash gigabytes); missing ones are downloaded to ``<file>.part`` and renamed after the
check, so an interrupted download never leaves a broken model behind. The Hugging Face mirror
of Settings > General replaces ``https://huggingface.co``.

>>> import tempfile, hashlib
>>> d = tempfile.mkdtemp(); p = os.path.join(d, 'm.bin')
>>> _ = open(p, 'wb').write(b'abc')
>>> ensure_files([{'url': 'http://unused', 'files': p,
...                'sha256_pre_calculated': hashlib.sha256(b'abc').hexdigest()}]) == [p]
True
>>> ensure_files([{'url': 'http://unused/', 'files': ['m.bin'], 'save_dir': d, 'concatenate_url_filename': 1}]) == [p]
True
"""
from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
import shutil
import tempfile
import threading
from typing import Callable, Dict, List, Optional

from . import shared
from .logger import logger as LOGGER


class ModelDownloadError(RuntimeError):
    pass


_HASH_LOCK = threading.Lock()


def _abs(path: str) -> str:
    return path if osp.isabs(path) else osp.join(shared.PROGRAM_PATH, path)


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def _hash_cache_path() -> str:
    return osp.join(shared.DATA_DIR, 'file_hashes.json')


def cached_sha256(path: str) -> str:
    """sha256 of ``path``, remembered by (size, mtime) in data/file_hashes.json."""
    st = os.stat(path)
    key = osp.abspath(path)
    sig = f'{st.st_size}:{int(st.st_mtime)}'
    with _HASH_LOCK:
        try:
            with open(_hash_cache_path(), 'r', encoding='utf8') as f:
                cache = json.load(f)
        except Exception:
            cache = {}
        ent = cache.get(key)
        if isinstance(ent, list) and len(ent) == 2 and ent[0] == sig:
            return ent[1]
    h = file_sha256(path)
    with _HASH_LOCK:
        try:
            with open(_hash_cache_path(), 'r', encoding='utf8') as f:
                cache = json.load(f)
        except Exception:
            cache = {}
        cache[key] = [sig, h]
        try:
            os.makedirs(osp.dirname(_hash_cache_path()), exist_ok=True)
            with open(_hash_cache_path(), 'w', encoding='utf8') as f:
                json.dump(cache, f)
        except OSError:
            pass
    return h


def _valid(path: str, sha: Optional[str]) -> bool:
    if not osp.exists(path):
        return False
    if osp.isdir(path) or not sha:
        return True
    return cached_sha256(path) == sha.lower()


def mirror_url(url: str) -> str:
    """
    >>> mirror_url('https://huggingface.co/a/b')
    'https://huggingface.co/a/b'
    """
    try:
        from .config import pcfg
        m = (pcfg.update.hf_mirror or '').strip().rstrip('/')
    except Exception:
        m = ''
    if m and url.startswith('https://huggingface.co'):
        return m + url[len('https://huggingface.co'):]
    return url


def _download(url: str, dst: str, sha: Optional[str], progress: Optional[Callable[[int, int], None]]) -> None:
    import requests
    url = mirror_url(url)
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


def _as_list(v, n: Optional[int] = None) -> List:
    if v is None:
        return [None] * (n or 0)
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _entry_targets(ent: Dict):
    files = _as_list(ent['files'])
    shas = _as_list(ent.get('sha256_pre_calculated'), len(files))
    shas += [None] * (len(files) - len(shas))
    saves = _as_list(ent.get('save_files')) or list(files)
    if ent.get('save_dir'):
        saves = [osp.join(ent['save_dir'], s) for s in saves]
    return files, [_abs(s) for s in saves], shas


def ensure_files(file_list: List[Dict], allow_download: bool = True,
                 progress: Optional[Callable[[int, int], None]] = None) -> List[str]:
    """Make sure every model file exists (and matches its sha256). Returns absolute paths."""
    out: List[str] = []
    for ent in file_list or []:
        files, saves, shas = _entry_targets(ent)
        if all(_valid(p, s) for p, s in zip(saves, shas)):
            out.extend(saves)
            continue
        if not allow_download:
            raise ModelDownloadError(f'Model file(s) missing: {", ".join(saves)}. Download {ent["url"]}.')
        mode = int(ent.get('concatenate_url_filename') or 0)
        archive = ent.get('archived_files')
        if archive:
            name = _as_list(archive)[0]
            tmp_dir = tempfile.mkdtemp(prefix='pdftrans_dl_')
            try:
                arc = osp.join(tmp_dir, name)
                url = ent['url'] + (name if mode == 1 else osp.basename(name) if mode == 2 else '')
                _download(url, arc, _as_list(ent.get('archive_sha256_pre_calculated'), 1)[0], progress)
                ext = osp.join(tmp_dir, 'x')
                shutil.unpack_archive(arc, ext, format='zip' if not osp.splitext(arc)[1] else None)
                for f, p, s in zip(files, saves, shas):
                    if _valid(p, s):
                        continue
                    src = osp.join(ext, f)
                    if not osp.exists(src):
                        raise ModelDownloadError(f'{f} not found in {name}')
                    os.makedirs(osp.dirname(p), exist_ok=True)
                    if osp.isdir(p):
                        shutil.rmtree(p)
                    shutil.move(src, p)
                    if not _valid(p, s):
                        raise ModelDownloadError(f'Checksum mismatch for {p} from {name}.')
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            for f, p, s in zip(files, saves, shas):
                if _valid(p, s):
                    continue
                url = ent['url'] + (f if mode == 1 else osp.basename(f) if mode == 2 else '')
                _download(url, p, s, progress)
        out.extend(saves)
    return out


def missing_files(file_list: List[Dict]) -> List[str]:
    """Paths of model files that are not there yet (no hashing)."""
    miss = []
    for ent in file_list or []:
        _, saves, _ = _entry_targets(ent)
        miss += [p for p in saves if not osp.exists(p)]
    return miss
