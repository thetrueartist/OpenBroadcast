"""OpenBroadcast consumes NvidiaTranslator as a pinned build artifact (translator/): the artifact must
match its pin byte for byte, its own build record must name the pinned commit unmodified, the pin
must record a passing gate run, and no translator source may be in this repository."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "translator" / "PIN.json").read_text())
ZIP = ROOT / "translator" / "sasslift-win64.zip"


def test_artifact_matches_its_pin():
    data = ZIP.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PIN["artifact"]["sha256"]
    assert len(data) == PIN["artifact"]["size"]


def test_artifact_was_built_from_the_pinned_commit_unmodified():
    with zipfile.ZipFile(ZIP) as z:
        build = json.loads(z.read("BUILD.json"))
        names = set(z.namelist())
    assert build == PIN["build"]
    assert build["commit"] == PIN["commit"] and len(PIN["commit"]) == 40 and build["dirty"] is False
    assert {"sasslift.exe", "LICENSE", "THIRD_PARTY_NOTICES.md"} <= names
    assert "_internal/sasslift/corpus.zip" in names           # the hardware test's kernels


def test_pin_records_a_passing_gate_run():
    g = PIN["gates"]
    assert g["result"] == "pass"
    for gate in ("tests", "differential validation", "saved regressions", "fuzzing", "AMD offline compilation"):
        assert g["summary"].get(gate) == "pass", gate


def test_no_translator_source_in_this_repository():
    """The translator's repository is private: only its build is consumed here."""
    assert not (ROOT / "vendor").exists() and not (ROOT / "compat" / "sasslift").exists()
    skip = {".git", "build", "dist"}
    hits = [p for p in ROOT.rglob("*.py") if not (skip & set(p.relative_to(ROOT).parts))
            and p.name in ("isa.py", "lift.py", "sassir.py", "translate_module.py")]
    assert not hits, hits
