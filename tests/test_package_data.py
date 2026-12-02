"""The Windows build bundles every file of the package that is not Python code: a file read at run
time but left out of openbroadcast.spec breaks only the installed app (1.1.1's hardware test and
setup could not read nvidia_runtimes.json)."""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _spec_list(name: str) -> list[str]:
    tree = ast.parse((ROOT / "openbroadcast.spec").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"openbroadcast.spec has no {name} list")


def _package_data() -> list[str]:
    return _spec_list("PACKAGE_DATA")


def test_every_non_python_file_of_the_package_is_bundled():
    listed = _package_data()
    files = subprocess.run(["git", "ls-files", "openbroadcast"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    data = [f for f in files if not f.endswith(".py")]
    assert data, "git ls-files found no package data"
    missing = [f for f in data if not any(f == p or f.startswith(p.rstrip("/") + "/") for p in listed)]
    assert not missing, f"not bundled by openbroadcast.spec: {missing}"
    optional = _spec_list("OPTIONAL_PACKAGE_DATA")
    required = [p for p in listed if p not in optional]
    assert "openbroadcast/setup/nvidia_runtimes.json" in required
    assert all((ROOT / p).exists() for p in required), [p for p in required if not (ROOT / p).exists()]
