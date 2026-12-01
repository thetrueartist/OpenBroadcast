"""OpenBroadcast consumes a pinned, unmodified revision of NvidiaTranslator (vendor/nvidiatranslator).

The copy must match its manifest byte for byte (fixes belong in the translator's repository, then
a new pin), and the pin must record that the revision passed the translator's validation gates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "nvidiatranslator"
sys.path.insert(0, str(ROOT / "scripts"))


def test_vendored_translator_matches_its_manifest():
    import vendor_translator as vt
    manifest = vt.read_manifest(VENDOR)
    actual = vt.files_of(VENDOR)
    assert manifest, "empty manifest"
    changed = sorted(n for n in manifest if actual.get(n) != manifest[n])
    extra = sorted(set(actual) - set(manifest))
    assert not changed, f"vendored files edited in place (fix upstream and re-pin): {changed[:5]}"
    assert not extra, f"files added to the vendored copy: {extra[:5]}"


def test_pin_records_a_passing_gate_run():
    pin = json.loads((VENDOR / "PIN.json").read_text())
    assert len(pin["commit"]) == 40
    assert pin["gates"]["result"] == "pass"
    for gate in ("tests", "differential validation", "saved regressions", "fuzzing", "AMD offline compilation"):
        assert pin["gates"]["summary"].get(gate) == "pass", gate


def test_there_is_one_translator():
    """No second copy of the translator in the application's tree."""
    assert not (ROOT / "compat" / "sasslift").exists()
    hits = [p for p in ROOT.rglob("isa.py") if "vendor" not in p.parts and ".git" not in p.parts
            and "build" not in p.parts and "dist" not in p.parts]
    assert not hits, hits


def test_the_tooling_imports_the_pinned_revision():
    sys.path.insert(0, str(ROOT / "compat"))
    import translator
    import sasslift
    assert Path(sasslift.__file__).resolve().is_relative_to(VENDOR.resolve())
    assert translator.HOOK.is_file() and translator.SELFTEST.is_file()
    assert translator.pin() == json.loads((VENDOR / "PIN.json").read_text())["commit"]
