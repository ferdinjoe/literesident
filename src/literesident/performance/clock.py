# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Windows processor-performance counter used as clock evidence.

psutil reports the same nominal clock for every sample on this platform, so a
frequency-drop fraction derived from it is always zero. Windows exposes
``\\Processor Information(_Total)\\% Processor Performance`` through PDH: the
current performance relative to the nominal clock, where values above 100% mean
turbo. It is read-only and changes no system setting.
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes

_PDH_FMT_DOUBLE = 0x00000200
_PDH_CSTATUS_VALID_DATA = 0x00000000
_PDH_CSTATUS_NEW_DATA = 0x00000001
_ERROR_SUCCESS = 0
_COUNTER_PATH = r"\Processor Information(_Total)\% Processor Performance"


class _PdhFmtCounterValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]


class ProcessorPerformanceCounter:
    """Read current CPU performance as a percentage of the nominal clock."""

    def __init__(self) -> None:
        self._pdh: ctypes.WinDLL | None = None
        self._query = ctypes.c_void_p()
        self._counter = ctypes.c_void_p()
        self._last_value: float | None = None
        self._last_attempt = time.monotonic()
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh.dll")
            pdh.PdhOpenQueryW.argtypes = [
                wintypes.LPCWSTR,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhOpenQueryW.restype = ctypes.c_long
            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                wintypes.LPCWSTR,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_long
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_long
            pdh.PdhGetFormattedCounterValue.argtypes = [
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(_PdhFmtCounterValue),
            ]
            pdh.PdhGetFormattedCounterValue.restype = ctypes.c_long
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_long
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != _ERROR_SUCCESS:
                return
            if (
                pdh.PdhAddEnglishCounterW(
                    self._query, _COUNTER_PATH, 0, ctypes.byref(self._counter)
                )
                != _ERROR_SUCCESS
            ):
                pdh.PdhCloseQuery(self._query)
                return
            self._pdh = pdh
            # PDH rejects the first formatted value until the query is collected once.
            pdh.PdhCollectQueryData(self._query)
        except (AttributeError, OSError):
            self._pdh = None

    @property
    def available(self) -> bool:
        return self._pdh is not None

    def read(self) -> float | None:
        if self._pdh is None:
            return None
        # The counter refreshes once per second; polling faster yields stale
        # values, and the first collection after priming can carry a spike.
        now = time.monotonic()
        if now - self._last_attempt < 1.0:
            return self._last_value
        self._last_attempt = now
        if self._pdh.PdhCollectQueryData(self._query) != _ERROR_SUCCESS:
            return self._last_value
        value = _PdhFmtCounterValue()
        if (
            self._pdh.PdhGetFormattedCounterValue(
                self._counter, _PDH_FMT_DOUBLE, None, ctypes.byref(value)
            )
            != _ERROR_SUCCESS
        ):
            return self._last_value
        if value.status not in (_PDH_CSTATUS_VALID_DATA, _PDH_CSTATUS_NEW_DATA):
            return self._last_value
        if value.value <= 0:
            return self._last_value
        self._last_value = float(value.value)
        return self._last_value

    def close(self) -> None:
        if self._pdh is not None and self._query:
            self._pdh.PdhCloseQuery(self._query)
        self._pdh = None
        self._counter = ctypes.c_void_p()
        self._query = ctypes.c_void_p()
