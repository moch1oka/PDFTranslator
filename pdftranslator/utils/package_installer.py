"""Install missing Python packages of a module (BT ``utils/package_installer.py`` +
``torch_install_helper.py``, slim).

- ``missing_requirements``: requirement strings whose distribution is absent or whose
  installed version does not satisfy the specifier;
- ``torch_profile``: which torch wheel index fits this machine: NVIDIA GPU with compute
  capability >= 7.5 -> CUDA 12.8 build, older NVIDIA -> CUDA 11.8, no NVIDIA -> CPU build
  (detected with ``nvidia-smi``, never by importing torch);
- ``pip_install``: ``python -m pip install`` into the running interpreter (the program's own
  environment created by scripts/install.ps1, never the system Python unless the program is
  run from it), with the PyPI mirror from Settings > General;
- ``ensure_requirements``: called before a module loads its model; installs what is missing
  when Settings > General > "Install missing libraries automatically" is on, else raises a
  ``ModuleRunError`` with the pip command to run.

>>> missing_requirements(['pip', 'no-such-dist-xyz>=1'])
['no-such-dist-xyz>=1']
>>> requirement_name('transformers>=4.57.6,<6'), requirement_name('httpx[socks,brotli]')
('transformers', 'httpx')
>>> _parse_gpus('NVIDIA GeForce RTX 4090, 8.9\\nOld GPU, N/A\\n')
[('NVIDIA GeForce RTX 4090', 8.9), ('Old GPU', None)]
>>> select_torch_profile([('RTX 2080', 7.5)])['name'], select_torch_profile([('GTX 1080', 6.1)])['name']
('cu128', 'cu118')
>>> select_torch_profile([])['name']
'cpu'
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .logger import logger as LOGGER

TORCH_FAMILY = ('torch', 'torchvision', 'torchaudio')
CUDA_CUTOFF = 7.5
TORCH_PROFILES = {
    'cu128': {'name': 'cu128', 'index_url': 'https://download.pytorch.org/whl/cu128',
              'requirements': ['torch==2.10.0', 'torchvision==0.25.0']},
    'cu118': {'name': 'cu118', 'index_url': 'https://download.pytorch.org/whl/cu118',
              'requirements': ['torch==2.7.1', 'torchvision==0.22.1']},
    'cpu': {'name': 'cpu', 'index_url': 'https://download.pytorch.org/whl/cpu',
            'requirements': ['torch==2.10.0', 'torchvision==0.25.0']},
}


def requirement_name(req: str) -> str:
    return re.split(r'[\[<>=!~;\s]', req.strip(), 1)[0]


def _norm(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def missing_requirements(reqs: Sequence[str]) -> List[str]:
    from importlib import metadata
    out = []
    for req in reqs or []:
        name = requirement_name(req)
        try:
            ver = metadata.version(name)
        except metadata.PackageNotFoundError:
            try:
                ver = metadata.version(_norm(name))
            except metadata.PackageNotFoundError:
                out.append(req)
                continue
        spec = req.strip()[len(name):].split(';', 1)[0]
        spec = re.sub(r'^\[[^\]]*\]', '', spec).strip()
        if spec:
            try:
                from packaging.specifiers import SpecifierSet
                if not SpecifierSet(spec).contains(ver, prereleases=True):
                    out.append(req)
            except Exception:
                pass
    return out


# ---- torch ------------------------------------------------------------------------------
def _find_nvidia_smi() -> Optional[str]:
    p = shutil.which('nvidia-smi')
    if p:
        return p
    if sys.platform == 'win32':
        for c in (osj(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'nvidia-smi.exe'),
                  osj(os.environ.get('ProgramFiles', r'C:\Program Files'), 'NVIDIA Corporation', 'NVSMI',
                      'nvidia-smi.exe')):
            if os.path.isfile(c):
                return c
    return None


def osj(*a) -> str:
    return os.path.join(*a)


def _parse_gpus(out: str) -> List[Tuple[str, Optional[float]]]:
    gpus = []
    for line in out.splitlines():
        name, _, cap = line.strip().partition(',')
        if not name.strip():
            continue
        try:
            c = float(cap.strip())
        except ValueError:
            c = None
        gpus.append((name.strip(), c))
    return gpus


def detect_nvidia_gpus() -> List[Tuple[str, Optional[float]]]:
    smi = _find_nvidia_smi()
    if not smi:
        return []
    for q in ('name,compute_cap', 'name'):
        try:
            r = subprocess.run([smi, f'--query-gpu={q}', '--format=csv,noheader,nounits'], capture_output=True,
                               text=True, timeout=10,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except Exception:
            return []
        if r.returncode == 0 and r.stdout.strip():
            return _parse_gpus(r.stdout)
    return []


def select_torch_profile(gpus: Sequence[Tuple[str, Optional[float]]]) -> Dict:
    if not gpus:
        return TORCH_PROFILES['cpu']
    if any(c is None or c < CUDA_CUTOFF for _, c in gpus):
        return TORCH_PROFILES['cu118']
    return TORCH_PROFILES['cu128']


def torch_profile() -> Dict:
    return select_torch_profile(detect_nvidia_gpus())


def companion_pins(torch_version: str) -> Dict:
    """torchvision / torchaudio builds that go with an installed torch, and its wheel index, so
    that installing one of them never replaces torch itself.

    >>> companion_pins('2.10.0+cpu')
    {'index_url': 'https://download.pytorch.org/whl/cpu', 'torchvision': 'torchvision==0.25.*', 'torchaudio': 'torchaudio==2.10.*'}
    >>> companion_pins('2.7.1+cu118')['torchvision'], companion_pins('2.7.1')['index_url']
    ('torchvision==0.22.*', '')
    """
    base, _, local = torch_version.partition('+')
    parts = base.split('.')
    out = {'index_url': f'https://download.pytorch.org/whl/{local}' if local else ''}
    if len(parts) >= 2 and parts[0] == '2' and parts[1].isdigit():
        minor = int(parts[1])
        out['torchvision'] = f'torchvision==0.{minor + 15}.*'
        out['torchaudio'] = f'torchaudio==2.{minor}.*'
    return out


def _installed_version(name: str) -> Optional[str]:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _loaded_distributions() -> Dict[str, Optional[str]]:
    """Installed distributions whose top-level package is imported in this process, with versions."""
    from importlib import metadata
    try:
        pkg_dists = metadata.packages_distributions()
    except Exception:
        return {}
    dists = {d for mod in list(sys.modules) if '.' not in mod for d in pkg_dists.get(mod, [])}
    return {d: _installed_version(d) for d in dists}


# ---- pip --------------------------------------------------------------------------------
# distributions that install the same import package; the key is left out of an install when one
# of its values is already there (rapidocr, meikiocr, easyocr ask for opencv-python-headless, whose
# cv2 would overwrite opencv-python's files)
SAME_PACKAGE = {
    'opencv-python-headless': ('opencv-python', 'opencv-contrib-python', 'opencv-contrib-python-headless'),
    'opencv-contrib-python-headless': ('opencv-contrib-python',),
}


def redundant_in(plan: Sequence[str], installed: Callable[[str], Optional[str]]) -> List[str]:
    """Entries of a pip install plan (``name==version``) whose import package another installed
    distribution already provides.

    >>> have = {'opencv-python': '5.1.0'}.get
    >>> redundant_in(['rapidocr==3.10.1', 'opencv-python-headless==5.1.0.95', 'shapely==2.2'], have)
    ['opencv-python-headless==5.1.0.95']
    >>> redundant_in(['opencv-python-headless==5.1'], {}.get)
    []
    """
    out = []
    for item in plan:
        alts = SAME_PACKAGE.get(_norm(requirement_name(item)), ())
        if any(installed(a) for a in alts):
            out.append(item)
    return out


def _install_plan(pkgs: Sequence[str], extra: Sequence[str]) -> Optional[List[str]]:
    """``name==version`` pip would install for ``pkgs`` (pip's --dry-run --report), None if pip
    cannot tell."""
    import json
    import tempfile
    fd, rep = tempfile.mkstemp(suffix='.json')
    os.close(fd)
    try:
        cmd = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '-q', '--dry-run',
               '--report', rep] + list(extra) + list(pkgs)
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf8', errors='replace',
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if r.returncode != 0:
            return None
        with open(rep, encoding='utf8') as f:
            data = json.load(f)
        return [f"{i['metadata']['name']}=={i['metadata']['version']}" for i in data.get('install', [])]
    except Exception:
        return None
    finally:
        try:
            os.remove(rep)
        except OSError:
            pass


def _pypi_mirror() -> str:
    try:
        from .config import pcfg
        return (pcfg.update.pypi_mirror or '').strip()
    except Exception:
        return ''


def pip_install(reqs: Sequence[str], log: Optional[Callable[[str], None]] = None, upgrade: bool = False) -> None:
    """Install ``reqs``; torch-family requirements go to the wheel index of ``torch_profile``."""
    log = log or LOGGER.info
    reqs = list(reqs)
    torch_reqs = [r for r in reqs if _norm(requirement_name(r)) in TORCH_FAMILY]
    other = [r for r in reqs if r not in torch_reqs]
    batches = []
    if torch_reqs:
        installed = _installed_version('torch')
        names = {_norm(requirement_name(r)) for r in torch_reqs}
        if installed and 'torch' not in names:
            # only torchvision / torchaudio: match the torch that is there (CPU or CUDA build)
            pins = companion_pins(installed)
            log(f'torch {installed} is installed; adding {", ".join(sorted(names))} for it')
            tr = [pins.get(n, n) for n in sorted(names)]
            index = pins['index_url'] or torch_profile()['index_url']
            batches.append((tr, ['--index-url', index]))
        else:
            prof = torch_profile()
            log(f'torch build: {prof["name"]} ({prof["index_url"]})')
            pinned = {requirement_name(r): r for r in prof['requirements']}
            tr = [pinned.get(requirement_name(r), requirement_name(r)) for r in torch_reqs]
            batches.append((tr, ['--index-url', prof['index_url']]))
    if other:
        mirror = _pypi_mirror()
        extra = ['--index-url', mirror] if mirror else []
        plan = _install_plan(other, extra)
        skip = redundant_in(plan, _installed_version) if plan else []
        if skip:
            # install exactly the rest of pip's plan, without its dependency resolution pulling
            # the skipped ones back in
            log(f'not installing {", ".join(skip)}: already provided by an installed package')
            batches.append(([p for p in plan if p not in skip], extra + ['--no-deps']))
        else:
            batches.append((other, extra))
    for pkgs, extra in batches:
        cmd = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check'] + (['-U'] if upgrade else []) \
            + extra + pkgs
        log('$ ' + ' '.join(cmd))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf8',
                             errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for line in p.stdout:
            line = line.rstrip()
            if line:
                log(line)
        if p.wait() != 0:
            raise RuntimeError(f'pip install failed for: {" ".join(pkgs)}')
    import importlib
    importlib.invalidate_caches()


def pip_command(reqs: Sequence[str]) -> str:
    return 'python -m pip install ' + ' '.join(f'"{r}"' if re.search(r'[<>\[\s]', r) else r for r in reqs)


def ensure_requirements(module_name: str, reqs: Sequence[str]) -> None:
    miss = missing_requirements(reqs)
    if not miss:
        return
    try:
        from .config import pcfg
        auto = bool(pcfg.update.auto_install)
    except Exception:
        auto = False
    from pdftranslator.modules.exceptions import ModuleRunError
    if not auto:
        raise ModuleRunError(f'{module_name} needs: {", ".join(miss)}. Install: {pip_command(miss)} '
                             '(or turn on Settings > General > Install missing libraries automatically).')
    LOGGER.info(f'{module_name}: installing {", ".join(miss)} ...')
    loaded = _loaded_distributions()
    try:
        pip_install(miss)
    except Exception as e:
        raise ModuleRunError(f'{module_name}: could not install {", ".join(miss)} ({e}). '
                             f'Run: {pip_command(miss)}') from e
    # pip may have replaced a package this process already imported (e.g. torch pulled in by a
    # dependency): the old copy stays in memory and mixing it with the new files breaks
    # (torchvision::nms does not exist, DLL errors). Only a restart fixes that.
    changed = sorted(d for d, v in loaded.items() if _installed_version(d) != v)
    if changed:
        raise ModuleRunError(f'{module_name}: installed {", ".join(miss)}, which also updated '
                             f'{", ".join(changed)} that is already loaded. Restart PDF Translator.')


def main(argv=None) -> int:
    """``python -m pdftranslator.utils.package_installer torch [auto|cpu|cu118|cu128]`` (used by
    scripts/install.ps1) or ``... detect`` (prints the build that fits)."""
    import argparse
    ap = argparse.ArgumentParser(prog='package_installer')
    ap.add_argument('what', choices=['torch', 'detect'])
    ap.add_argument('build', nargs='?', default='auto', choices=['auto', 'cpu', 'cu118', 'cu128'])
    a = ap.parse_args(argv)
    gpus = detect_nvidia_gpus()
    prof = select_torch_profile(gpus) if a.build == 'auto' else TORCH_PROFILES[a.build]
    print('GPUs:', ', '.join(f'{n} (compute {c})' for n, c in gpus) or 'no NVIDIA GPU')
    print('torch build:', prof['name'], prof['index_url'])
    if a.what == 'detect':
        return 0
    cmd = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--index-url', prof['index_url']] \
        + prof['requirements']
    print('$', ' '.join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == '__main__':
    sys.exit(main())
