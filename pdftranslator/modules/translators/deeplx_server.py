"""Start the bundled DeepLX/DLX server (``tools/deeplx/deeplx_windows_amd64.exe``, downloaded
from the official release on first use) when the ``deeplx_api`` translator points at a local
URL that nothing listens on. The server binds to 127.0.0.1 only and is stopped when the
program exits. Not a translator module itself (its
name does not match ``trans_*.py``).
"""
import atexit
import os
import os.path as osp
import socket
import subprocess
import threading
import time
from typing import Optional, Tuple
from urllib.parse import urlparse

from pdftranslator.utils import shared

from .base import LOGGER, ProviderError

DEEPLX_EXE = osp.join(shared.PROGRAM_PATH, 'tools', 'deeplx', 'deeplx_windows_amd64.exe')
# official DLX release; downloaded on first use (not kept in the repository), sha256-checked
DEEPLX_DOWNLOAD = {
    'url': 'https://github.com/OwO-Network/DLX/releases/download/v1.3.2/deeplx_windows_amd64.exe',
    'files': 'tools/deeplx/deeplx_windows_amd64.exe',
    'sha256_pre_calculated': '3f406b499424fc0cc6bc1b0f6aa656625d88f67469c10093e4001b8d7427e9dc',
}

_LOCK = threading.Lock()
_PROC: Optional[subprocess.Popen] = None


def local_endpoint(url: str) -> Optional[Tuple[str, int]]:
    """(host to connect to, port) when ``url`` is on this machine, else None.

    >>> local_endpoint('http://127.0.0.1:1188/translate')
    ('127.0.0.1', 1188)
    >>> local_endpoint('http://localhost/translate')
    ('127.0.0.1', 80)
    >>> local_endpoint('https://deeplx.example.com/translate') is None
    True
    """
    u = urlparse((url or '').strip())
    host = (u.hostname or '').lower()
    if host not in ('127.0.0.1', 'localhost'):
        return None
    try:
        port = u.port or (443 if u.scheme == 'https' else 80)
    except ValueError:
        return None
    return '127.0.0.1', port


def port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def stop_server() -> None:
    global _PROC
    with _LOCK:
        proc, _PROC = _PROC, None
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()


def ensure_server(url: str, proxy: str = '', wait: float = 15.0) -> bool:
    """Make sure a local ``url`` has a server; start the bundled one if needed.
    Returns True when this call started it. Remote URLs are left alone."""
    global _PROC
    ep = local_endpoint(url)
    if ep is None or port_open(*ep):
        return False
    host, port = ep
    if os.name != 'nt':
        raise ProviderError(f'No DeepLX server at {url}: start a DeepLX/DLX server or change the API URL '
                            '(the bundled one is for Windows).')
    if not osp.exists(DEEPLX_EXE) or osp.getsize(DEEPLX_EXE) == 0:
        from pdftranslator.utils.model_download import ensure_files
        LOGGER.info('Downloading DeepLX (DLX v1.3.2, 24.5 MB)')
        try:
            ensure_files([dict(DEEPLX_DOWNLOAD, files=DEEPLX_EXE)])
        except Exception as e:
            raise ProviderError(f'No DeepLX server at {url}, and DeepLX could not be downloaded ({e}): '
                                'start a DeepLX/DLX server or change the API URL.') from e
    with _LOCK:
        if _PROC is None or _PROC.poll() is not None:
            cmd = [DEEPLX_EXE, '-ip', '127.0.0.1', '-port', str(port)]
            if proxy:
                cmd += ['-proxy', proxy]
            LOGGER.info(f'Starting DeepLX on 127.0.0.1:{port}')
            _PROC = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        proc = _PROC
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if port_open(host, port):
            return True
        if proc.poll() is not None:
            raise ProviderError(f'DeepLX exited at start (code {proc.returncode}); is port {port} in use?')
        time.sleep(0.2)
    raise ProviderError(f'DeepLX did not open port {port} within {wait:.0f} s.')


atexit.register(stop_server)
