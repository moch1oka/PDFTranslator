"""Updates from a GitHub fork (BT ``utils/updater.py``, adapted).

The fork is ``Settings > General > Update source`` ("owner/repo" or a GitHub URL) and its
branch. Two ways, picked automatically:

- the program folder is a git checkout: ``git fetch <fork> <branch>``; an update is the
  commits ``HEAD..FETCH_HEAD``. Updating stashes local changes (BT does the same and tells
  the user how to get them back), then fast-forwards (``git merge --ff-only``); a diverged
  checkout is not touched. Uses the user's own git credentials, so private forks work;
- otherwise (a zip install): the fork's latest GitHub release; its version tag is compared
  with ``pdftranslator.__version__``, the source zip is downloaded, the current program is
  copied to ``data/last_version`` and the new files are copied over it (``config``, ``data``,
  ``fonts``, ``logs`` and the cache are never touched).

After an update, requirements.txt is installed again when it changed.

Version marking: ``version_string()`` is ``__version__`` plus the short commit of a git
checkout (``0.2.0+2c2112d``), shown in the title bar menu and the update dialog.

>>> parse_fork('moch1oka/PDFTranslator'), parse_fork('https://github.com/a/b.git')
(('moch1oka', 'PDFTranslator'), ('a', 'b'))
>>> is_newer('0.1.0', 'v0.2.0'), is_newer('0.2.0', '0.2.0'), is_newer('0.10.0', '0.9.1')
(True, False, False)
"""
from __future__ import annotations

import os
import os.path as osp
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from . import shared
from .logger import logger as LOGGER

KEEP_DIRS = {'config', 'data', 'fonts', 'logs', '.pdftrans_cache', '.git', '.venv', 'venv', 'python', '.pytest_cache'}
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def parse_fork(fork: str) -> Tuple[str, str]:
    s = (fork or '').strip().rstrip('/')
    s = re.sub(r'\.git$', '', s)
    m = re.search(r'github\.com[/:]([^/]+)/([^/]+)$', s)
    if m:
        return m.group(1), m.group(2)
    parts = s.split('/')
    if len(parts) == 2 and all(parts):
        return parts[0], parts[1]
    raise ValueError(f'Update source must be "owner/repo" or a GitHub URL: {fork!r}')


def fork_url(fork: str) -> str:
    o, r = parse_fork(fork)
    return f'https://github.com/{o}/{r}.git'


def _vkey(v: str):
    v = re.sub(r'^[^\d]*', '', (v or '').strip())
    return [int(x) if x.isdigit() else x for x in re.split(r'[.\-+]', v) if x]


def is_newer(local: str, remote: str) -> bool:
    try:
        from packaging.version import Version
        return Version(re.sub(r'^[^\d]*', '', remote)) > Version(re.sub(r'^[^\d]*', '', local).split('+')[0])
    except Exception:
        return _vkey(remote) > _vkey(local)


def program_root() -> str:
    return shared.PROGRAM_PATH


def _git(*args, cwd: Optional[str] = None, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(['git', *args], cwd=cwd or program_root(), capture_output=True, text=True,
                          encoding='utf8', errors='replace', timeout=timeout, creationflags=NO_WINDOW)


def is_git_checkout() -> bool:
    if not osp.isdir(osp.join(program_root(), '.git')) or shutil.which('git') is None:
        return False
    try:
        return _git('rev-parse', '--is-inside-work-tree', timeout=15).stdout.strip() == 'true'
    except Exception:
        return False


def current_commit() -> str:
    if not is_git_checkout():
        return ''
    try:
        return _git('rev-parse', '--short', 'HEAD', timeout=15).stdout.strip()
    except Exception:
        return ''


def version_string() -> str:
    from pdftranslator import __version__
    c = current_commit()
    return f'{__version__}+{c}' if c else __version__


@dataclass
class UpdateInfo:
    method: str                     # 'git' or 'release'
    current: str
    latest: str = ''
    available: bool = False
    notes: List[str] = field(default_factory=list)   # commit subjects or release notes
    zip_url: str = ''
    error: str = ''


def check(fork: str, branch: str = 'main') -> UpdateInfo:
    """What the fork offers compared with this install (network; run off the GUI thread)."""
    cur = version_string()
    if is_git_checkout():
        info = UpdateInfo('git', cur)
        try:
            r = _git('fetch', '--quiet', fork_url(fork), branch or 'main')
            if r.returncode != 0:
                info.error = (r.stderr or r.stdout).strip()[:400] or 'git fetch failed'
                return info
            ahead = _git('rev-list', '--count', 'FETCH_HEAD..HEAD').stdout.strip()
            log = _git('log', '--format=%h %s', 'HEAD..FETCH_HEAD').stdout.strip().splitlines()
            info.latest = _git('rev-parse', '--short', 'FETCH_HEAD').stdout.strip()
            info.notes = log[:50]
            info.available = bool(log)
            if info.available and ahead not in ('', '0'):
                info.error = (f'This checkout has {ahead} commit(s) the fork does not have: '
                              'it cannot be fast-forwarded; update it with git yourself.')
        except Exception as e:
            info.error = str(e)
        return info
    from pdftranslator import __version__
    info = UpdateInfo('release', __version__)
    try:
        import requests
        o, r = parse_fork(fork)
        headers = {'Accept': 'application/vnd.github+json'}
        tok = os.environ.get('GITHUB_TOKEN', '').strip()
        if tok:
            headers['Authorization'] = f'Bearer {tok}'
        resp = requests.get(f'https://api.github.com/repos/{o}/{r}/releases/latest', headers=headers, timeout=20)
        if resp.status_code == 404:
            info.error = (f'{o}/{r} has no release (or is private: set GITHUB_TOKEN, or install with git so '
                          'updates use your git sign-in).')
            return info
        resp.raise_for_status()
        d = resp.json()
        info.latest = str(d.get('tag_name') or '')
        info.zip_url = str(d.get('zipball_url') or '')
        info.notes = [ln for ln in str(d.get('body') or '').splitlines() if ln.strip()][:50]
        info.available = bool(info.latest) and is_newer(__version__, info.latest)
    except Exception as e:
        info.error = str(e)
    return info


def _requirements_hash() -> str:
    p = osp.join(program_root(), 'requirements.txt')
    try:
        with open(p, 'rb') as f:
            import hashlib
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return ''


def _install_requirements(log: Callable[[str], None]) -> None:
    from .package_installer import pip_install
    req = osp.join(program_root(), 'requirements.txt')
    reqs = [ln.split('#', 1)[0].strip() for ln in open(req, encoding='utf8') if ln.split('#', 1)[0].strip()]
    reqs = [r for r in reqs if not r.startswith('-')]
    from .package_installer import missing_requirements
    miss = missing_requirements(reqs)
    if miss:
        log('Installing new requirements: ' + ', '.join(miss))
        pip_install(miss, log=log)


def apply(info: UpdateInfo, fork: str, branch: str = 'main', log: Callable[[str], None] = LOGGER.info) -> str:
    """Install the update described by ``info``. Returns a message for the user."""
    before = _requirements_hash()
    if info.method == 'git':
        msg = ''
        if _git('status', '--porcelain').stdout.strip():
            r = _git('stash', 'push', '--include-untracked', '-m', 'pdftranslator-update')
            if r.returncode != 0:
                raise RuntimeError('git stash failed: ' + (r.stderr or r.stdout).strip())
            msg = 'Local changes were saved with git stash (get them back with: git stash pop).\n'
            log(msg.strip())
        r = _git('fetch', '--quiet', fork_url(fork), branch or 'main')
        if r.returncode != 0:
            raise RuntimeError('git fetch failed: ' + (r.stderr or r.stdout).strip())
        r = _git('merge', '--ff-only', 'FETCH_HEAD')
        log(r.stdout.strip())
        if r.returncode != 0:
            raise RuntimeError('git merge --ff-only failed: ' + (r.stderr or r.stdout).strip())
    else:
        if not info.zip_url:
            raise RuntimeError('no release archive')
        import requests
        tmp = tempfile.mkdtemp(prefix='pdftrans_update_')
        try:
            zp = osp.join(tmp, 'src.zip')
            log(f'Downloading {info.zip_url}')
            headers = {}
            tok = os.environ.get('GITHUB_TOKEN', '').strip()
            if tok:
                headers['Authorization'] = f'Bearer {tok}'
            with requests.get(info.zip_url, stream=True, timeout=(15, 300), headers=headers) as r:
                r.raise_for_status()
                with open(zp, 'wb') as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
            with zipfile.ZipFile(zp) as z:
                z.extractall(osp.join(tmp, 'x'))
            tops = os.listdir(osp.join(tmp, 'x'))
            src = osp.join(tmp, 'x', tops[0]) if len(tops) == 1 else osp.join(tmp, 'x')
            root = program_root()
            backup = osp.join(root, 'data', 'last_version')
            log(f'Backing up the current program to {backup}')
            shutil.rmtree(backup, ignore_errors=True)
            os.makedirs(backup, exist_ok=True)
            for name in os.listdir(root):
                if name in KEEP_DIRS:
                    continue
                s = osp.join(root, name)
                (shutil.copytree if osp.isdir(s) else shutil.copy2)(s, osp.join(backup, name))
            for name in os.listdir(src):
                if name in KEEP_DIRS:
                    continue
                s, d = osp.join(src, name), osp.join(root, name)
                if osp.isdir(s):
                    shutil.copytree(s, d, dirs_exist_ok=True)
                else:
                    shutil.copy2(s, d)
            msg = f'Updated to {info.latest}. The previous version is in data/last_version.\n'
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if _requirements_hash() != before:
        try:
            _install_requirements(log)
        except Exception as e:
            msg += f'Installing the new requirements failed ({e}); run: python -m pip install -r requirements.txt\n'
    return msg + 'Restart PDF Translator to use the new version.'
