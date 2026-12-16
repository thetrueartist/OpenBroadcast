"""Sample GPU memory and engine utilisation while a test stage runs (Windows).

Uses Windows' own performance counters through `typeperf`, which ships with Windows and needs no
administrator rights and no vendor tool:

    \\GPU Adapter Memory(*)\\Dedicated Usage      bytes of VRAM in use, per adapter
    \\GPU Engine(*)\\Utilization Percentage       per process and engine (3D, Compute, Copy, ...)

    with GpuSampler(Path("stage.csv")) as s:
        run_the_stage()
    print(s.summary())   # peak VRAM per adapter, mean/peak utilisation per engine type

These counters describe the whole GPU, not only the test, so close other GPU-heavy programs for
meaningful numbers. Counter names are English; on a Windows installed in another language
`typeperf` cannot find them and the summary says so instead of failing the run.
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from pathlib import Path


def _system32(exe: str) -> str:
    """A Windows tool by its full path, so that no program of that name in the working folder runs."""
    p = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / exe
    return str(p) if p.is_file() else exe.removesuffix(".exe")


COUNTERS = (r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Engine(*)\Utilization Percentage",
            # what a GPU out of memory of its own borrows from the computer's, and the computer's own:
            # a test that passes with the machine out of memory says so
            r"\GPU Adapter Memory(*)\Shared Usage", r"\Memory\Available MBytes",
            r"\Memory\% Committed Bytes In Use")
_ENGINE = re.compile(r"GPU Engine\((?P<inst>[^)]*)\)\\Utilization Percentage", re.I)
_ADAPTER = re.compile(r"GPU Adapter Memory\((?P<inst>[^)]*)\)\\Dedicated Usage", re.I)
_SHARED = re.compile(r"GPU Adapter Memory\((?P<inst>[^)]*)\)\\Shared Usage", re.I)
_AVAILABLE = re.compile(r"\\Memory\\Available MBytes", re.I)
_COMMITTED = re.compile(r"\\Memory\\% Committed Bytes In Use", re.I)
_PID = re.compile(r"pid_(\d+)_", re.I)
_FIELDS = re.compile(r"luid_(?P<luid>0x[0-9a-f]+_0x[0-9a-f]+)_phys_(?P<phys>\d+)(?:_eng_(?P<eng>\d+)_engtype_(?P<type>\w+))?",
                     re.I)


class GpuSampler:
    def __init__(self, csv_path: Path, interval_s: int = 1):
        self.csv_path = Path(csv_path)
        self.interval_s = max(1, int(interval_s))
        self.proc: subprocess.Popen | None = None
        self.error = ""

    def __enter__(self) -> "GpuSampler":
        if os.name != "nt":
            self.error = "GPU counters are only sampled on Windows"
            return self
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.proc = subprocess.Popen(
                [_system32("typeperf.exe"), *COUNTERS, "-si", str(self.interval_s), "-f", "CSV", "-o",
                 str(self.csv_path), "-y"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=0x08000000 if sys.platform == "win32" else 0)       # no console window
        except OSError as e:
            self.error = f"typeperf could not start: {e}"
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def summary(self, own_pids=()) -> dict:
        if self.error:
            return {"error": self.error}
        if not self.csv_path.exists():
            return {"error": "typeperf wrote no samples (counters unavailable, or the stage ended "
                             "within the first interval)"}
        return summarise(self.csv_path, own_pids)


def _num(v: str) -> float | None:
    try:
        return float(v.strip().replace(",", "."))          # typeperf writes numbers as the user's region does
    except (TypeError, ValueError):
        return None


def summarise(csv_path: Path, own_pids=()) -> dict:
    """Peak dedicated VRAM per adapter (MiB) and, per engine type, the mean and peak over samples
    of the busiest engine of that type (per-process utilisation summed per engine). `own_pids`:
    the stage's own processes, which are not "other programs" (typeperf sometimes starts late
    enough to list a worker the stage has just started: in 1.1.24's run the one it named was)."""
    with open(csv_path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = [r for r in csv.reader(f) if r]
    if len(rows) < 2:
        return {"error": "no samples"}
    header, samples = rows[0], rows[1:]
    mem_cols: dict[int, str] = {}
    shared_cols: dict[int, str] = {}
    eng_cols: dict[int, tuple] = {}
    pid_cols: dict[int, str] = {}
    available_col = committed_col = None
    for i, name in enumerate(header):
        m = _ADAPTER.search(name)
        if m:
            f = _FIELDS.search(m["inst"])
            mem_cols[i] = f["luid"] if f else m["inst"]
            continue
        m = _SHARED.search(name)
        if m:
            f = _FIELDS.search(m["inst"])
            shared_cols[i] = f["luid"] if f else m["inst"]
            continue
        m = _ENGINE.search(name)
        if m:
            f = _FIELDS.search(m["inst"])
            if f and f["type"]:
                eng_cols[i] = (f["luid"], f["phys"], f["eng"], f["type"])
                pid = _PID.search(m["inst"])
                if pid and f["type"].lower().startswith("compute"):
                    pid_cols[i] = pid.group(1)
            continue
        if _AVAILABLE.search(name):
            available_col = i
        elif _COMMITTED.search(name):
            committed_col = i
    peak_mem: dict[str, float] = {}
    peak_shared: dict[str, float] = {}
    per_type: dict[str, list[float]] = {}
    per_pid: dict[str, list[float]] = {}
    available: list[float] = []
    committed: list[float] = []
    for row in samples:
        mem: dict[str, float] = {}
        for i, luid in mem_cols.items():
            v = _num(row[i]) if i < len(row) else None
            if v is not None:
                mem[luid] = mem.get(luid, 0.0) + v
        for luid, v in mem.items():
            peak_mem[luid] = max(peak_mem.get(luid, 0.0), v)
        for i, luid in shared_cols.items():
            v = _num(row[i]) if i < len(row) else None
            if v is not None:
                peak_shared[luid] = max(peak_shared.get(luid, 0.0), v)
        for col, into in ((available_col, available), (committed_col, committed)):
            v = _num(row[col]) if col is not None and col < len(row) else None
            if v is not None:
                into.append(v)
        by_pid: dict[str, float] = {}
        for i, pid in pid_cols.items():
            v = _num(row[i]) if i < len(row) else None
            # (typeperf now and then writes a number that is no percentage, 1.6e12 in one run)
            by_pid[pid] = by_pid.get(pid, 0.0) + (v if v is not None and 0.0 <= v <= 100.0 else 0.0)
        for pid, v in by_pid.items():
            per_pid.setdefault(pid, []).append(v)
        engines: dict[tuple, float] = {}
        for i, key in eng_cols.items():
            v = _num(row[i]) if i < len(row) else None
            if v is not None:
                engines[key] = engines.get(key, 0.0) + v
        busiest: dict[str, float] = {}
        for (_luid, _phys, _eng, typ), v in engines.items():
            busiest[typ] = max(busiest.get(typ, 0.0), min(v, 100.0))
        for typ, v in busiest.items():
            per_type.setdefault(typ, []).append(v)
    out = {
        "samples": len(samples),
        "peak_dedicated_vram_mib": {k: round(v / (1 << 20), 1) for k, v in peak_mem.items()},
        "engine_utilisation_percent": {t: {"mean": round(sum(v) / len(v), 1), "peak": round(max(v), 1)}
                                       for t, v in sorted(per_type.items()) if v},
    }
    if any(peak_shared.values()):
        out["peak_shared_gpu_memory_mib"] = {k: round(v / (1 << 20), 1) for k, v in peak_shared.items() if v}
    if available:
        out["system_memory"] = {"least_available_mib": round(min(available)),
                                **({"peak_committed_percent": round(max(committed), 1)} if committed else {})}
    # typeperf lists the processes that were there when it started: as a rule not the workers a
    # stage starts afterwards, and those it does list are left out by their process ids. What the
    # others took of the GPU's compute engine, the stage's figures did not have.
    own = {str(int(p)) for p in own_pids if p}
    others = {pid: (sum(v) / len(samples), max(v)) for pid, v in per_pid.items() if v and pid not in own}
    busy = sorted(((pid, m, pk) for pid, (m, pk) in others.items() if m >= 1.0), key=lambda t: -t[1])
    if busy:
        out["other_processes_on_compute"] = {
            "mean_percent": round(sum(m for _, m, _ in busy), 1),
            "processes": [{"pid": int(pid), "mean_percent": round(m, 1), "peak_percent": round(min(pk, 100.0), 1)}
                          for pid, m, pk in busy[:5]]}
    return out
