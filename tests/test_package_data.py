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


def test_every_place_that_names_the_version_agrees():
    """The app, the installer and the package metadata carry one version (the Release workflow
    checks the app's against the tag)."""
    import re

    from openbroadcast.branding import APP_VERSION
    root = ROOT
    project = (root / "pyproject.toml").read_text(encoding="utf-8").split("[project]", 1)[1]
    assert re.search(r'^version = "([^"]+)"', project, re.M).group(1) == APP_VERSION
    iss = (root / "installer" / "openbroadcast.iss").read_text(encoding="utf-8")
    assert re.search(r'#define AppVersion "([^"]+)"', iss).group(1) == APP_VERSION
    assert (root / "docs" / "release-notes" / f"{APP_VERSION}.md").is_file()


def test_every_model_download_names_a_revision():
    """A model's URL names the commit or release it comes from, not a branch: the files of a branch
    change, and a build then stops at the SHA-256 check (the DeepFilterNet graphs, December 2026)."""
    import re
    from openbroadcast.core.models import MODELS
    for m in MODELS.values():
        assert len(m.sha256) == 64 and m.size > 0, m.key
        assert "/resolve/main/" not in m.url and "/raw/main/" not in m.url, m.key
        if "huggingface.co" in m.url:
            assert re.search(r"/resolve/[0-9a-f]{40}/", m.url), m.key
        else:
            assert "/releases/download/" in m.url, m.key

