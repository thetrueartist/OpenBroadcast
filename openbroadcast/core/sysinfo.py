"""The memory this process and the computer are using, for the application's log.

1.1.22's export took the computer down twice and the log had nothing about memory in it: a line a
minute would have shown the application's own growing. No dependency: Windows' own calls through
ctypes, /proc elsewhere."""
from __future__ import annotations

import os

MB = 1 << 20


def memory() -> dict:
    """{"process_mb", "available_mb", "total_mb", "commit_percent"} as whole numbers; the keys that
    could be read (none where nothing could)."""
    try:
        return _windows() if os.name == "nt" else _proc()
    except Exception:  # noqa: BLE001  (a diagnostic: never a reason for anything to fail)
        return {}


def _windows() -> dict:
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):                      # PROCESS_MEMORY_COUNTERS_EX
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    class Status(ctypes.Structure):                        # MEMORYSTATUSEX
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    k32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
    k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    out: dict = {}
    c = Counters()
    c.cb = ctypes.sizeof(Counters)
    if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        # what it has committed, in memory or paged out (PrivateUsage; where that is not filled in,
        # the same figure under its older name, or what it has in memory)
        out["process_mb"] = int((c.PrivateUsage or c.PagefileUsage or c.WorkingSetSize) // MB)
    s = Status()
    s.dwLength = ctypes.sizeof(Status)
    if k32.GlobalMemoryStatusEx(ctypes.byref(s)):
        out["available_mb"] = int(s.ullAvailPhys // MB)
        out["total_mb"] = int(s.ullTotalPhys // MB)
        if s.ullTotalPageFile:                             # the commit limit, and what is left of it
            out["commit_percent"] = int(round(100 * (1 - s.ullAvailPageFile / s.ullTotalPageFile)))
    return out


def _proc() -> dict:
    out: dict = {}
    fields: dict = {}
    for path in ("/proc/self/status", "/proc/meminfo"):
        try:
            with open(path, encoding="ascii", errors="replace") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    v = v.split()
                    if v and v[0].isdigit():
                        fields[k] = int(v[0]) * 1024       # kB
        except OSError:
            pass
    if "VmRSS" in fields:
        out["process_mb"] = fields["VmRSS"] // MB
    if "MemAvailable" in fields:
        out["available_mb"] = fields["MemAvailable"] // MB
    if "MemTotal" in fields:
        out["total_mb"] = fields["MemTotal"] // MB
    if fields.get("CommitLimit"):
        out["commit_percent"] = int(round(100 * fields.get("Committed_AS", 0) / fields["CommitLimit"]))
    return out


def line(m: dict) -> str:
    """As the log says it; "" when nothing could be read."""
    parts = []
    if "process_mb" in m:
        parts.append(f"the application {m['process_mb']} MB")
    if "available_mb" in m:
        parts.append(f"the computer {m['available_mb']} MB free" + (f" of {m['total_mb']}" if "total_mb" in m else ""))
    if "commit_percent" in m:
        parts.append(f"{m['commit_percent']}% of what it can commit in use")
    return "memory: " + ", ".join(parts) if parts else ""
