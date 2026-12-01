"""The Windows locks (locks/, from scripts/lock_requirements.py) cover every requirement, with the
Windows-only packages a lock made on another OS can silently lose, and every line hash-pinned."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCKS = sorted((ROOT / "locks").glob("windows-py*.txt"))


def _packages(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    return {m.group(1).lower().replace("_", "-"): m.group(2)
            for m in re.finditer(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)", text, re.M)}


def _requirements() -> set[str]:
    """requirements.txt's packages that apply on Windows."""
    names = set()
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        spec, _, marker = line.split("#", 1)[0].partition(";")
        if not spec.strip() or re.search(r'sys_platform\s*!=\s*"win32"', marker):
            continue
        names.add(re.split(r"[<>=!~ \[]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-"))
    return names


def test_locks_exist_for_the_bootstrap_pythons():
    names = {p.name for p in LOCKS}
    for v in ("311", "312", "313", "314"):
        assert f"windows-py{v}.txt" in names
    assert "windows-py312-build.txt" in names


@pytest.mark.parametrize("lock", LOCKS, ids=lambda p: p.name)
def test_lock_is_complete_for_windows_and_fully_hashed(lock):
    pkgs = _packages(lock)
    assert "onnxruntime-directml" in pkgs and "onnxruntime" not in pkgs   # DirectML, not the CPU build
    assert _requirements() <= set(pkgs), _requirements() - set(pkgs)
    if lock.name.endswith("-build.txt"):
        assert {"pyinstaller", "pefile", "pywin32-ctypes"} <= set(pkgs)
    # every pinned package carries at least one hash
    entries = re.split(r"\n(?=[A-Za-z0-9_.\-]+==)", lock.read_text(encoding="utf-8").split("\n", 3)[-1])
    for e in entries:
        if "==" in e:
            assert re.search(r"--hash=sha256:[0-9a-f]{64}", e), e.splitlines()[0]
