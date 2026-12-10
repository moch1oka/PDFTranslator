"""Let the app use the whole CPU.

* Windows 11 puts processes whose window is in the background (or that it guesses are
  background work) on "EcoQoS": efficiency cores / lower clocks, so Python reports a busy
  thread while the CPU graph stays at ~30 %. ``SetProcessInformation(ProcessPowerThrottling)``
  with the execution-speed bit controlled and off opts the process out (HighQoS).
* OpenCV / torch / ONNX Runtime thread pools are sized to the CPU count.
"""
from __future__ import annotations

import os
import sys

from .logger import logger as LOGGER


def disable_power_throttling() -> bool:
    if sys.platform != 'win32':
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
            _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]

        PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4
        ProcessPowerThrottling = 4
        st = PROCESS_POWER_THROTTLING_STATE(PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                            PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                                            | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, 0)
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetProcessInformation.restype = wintypes.BOOL
        ok = bool(k32.SetProcessInformation(k32.GetCurrentProcess(), ProcessPowerThrottling,
                                            ctypes.byref(st), ctypes.sizeof(st)))
        if not ok:
            LOGGER.debug(f'SetProcessInformation failed: {ctypes.get_last_error()}')
        return ok
    except Exception as e:  # older Windows: nothing to do
        LOGGER.debug(f'power throttling not changed: {e}')
        return False


def use_all_cores() -> None:
    n = os.cpu_count() or 1
    try:
        import cv2
        cv2.setNumThreads(n)
    except Exception:
        pass
    if 'torch' in sys.modules:
        try:
            sys.modules['torch'].set_num_threads(max(1, n))
        except Exception:
            pass


def tune_process() -> None:
    disable_power_throttling()
    use_all_cores()
