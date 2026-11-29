import json
import re
from pathlib import Path

import pytest

from openbroadcast import i18n

LOC = Path(i18n.__file__).parent / "locales"
TEMPLATE = json.loads((LOC / "_template.json").read_text(encoding="utf-8"))
LOCALES = sorted(p for p in LOC.glob("*.json") if not p.name.startswith("_"))
PH = re.compile(r"\{(\w+)\}")


def test_template_not_empty():
    assert len(TEMPLATE) > 200


@pytest.mark.parametrize("path", LOCALES, ids=lambda p: p.stem)
def test_locale_keys_and_placeholders(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = {k: v for k, v in data.items() if not k.startswith("@")}
    unknown = sorted(set(entries) - set(TEMPLATE))
    assert not unknown, f"{path.stem}: keys not in template: {unknown[:5]}"
    for k, v in entries.items():
        assert set(PH.findall(k)) == set(PH.findall(v)), f"{path.stem}: placeholder mismatch in {k!r}"
    coverage = len(entries) / len(TEMPLATE)
    assert coverage > 0.95, f"{path.stem}: only {coverage:.0%} translated"
    assert path.stem in i18n.LANGUAGES


def test_load_and_format(monkeypatch):
    if not LOCALES:
        pytest.skip("no locales")
    code = LOCALES[0].stem
    assert i18n.load(code) == code
    assert i18n.tr("Noise removal") != "Noise removal"
    assert "Webcam" in i18n.tr("Saved snapshot at {path}", path="Webcam.png")
    assert i18n.tr("unknown string stays") == "unknown string stays"
    i18n.load("en")
    assert i18n.tr("Noise removal") == "Noise removal"


def test_system_language_fallbacks(monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_LANG", "xx-YY")
    assert i18n.system_language() == "xx-YY"
