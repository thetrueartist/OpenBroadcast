"""Collect every translatable UI string into openbroadcast/locales/_template.json.

Static pass: string constants passed to tr()/label()/Section.row() anywhere in the package.
Runtime pass: builds every page and dialog offscreen with tr() recording enabled, plus the
effect catalog, so strings routed through helpers are found too.
"""
import ast
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["OPENBROADCAST_I18N_RECORD"] = "1"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPENBROADCAST_OFFLINE", "1")
os.environ.setdefault("OPENBROADCAST_HOME", str(ROOT / "build" / "i18n_home"))

CALLS = {"tr", "label", "N_"}


def static_strings() -> set[str]:
    out = set()
    for path in (ROOT / "openbroadcast").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else "")
            idx = []
            if name in CALLS:
                idx = [0]
            elif name == "row":
                idx = [0, 2]
            elif name == "Section":
                idx = [0, 3]
            for i in idx:
                if i < len(node.args) and isinstance(node.args[i], ast.Constant) and isinstance(node.args[i].value, str):
                    out.add(node.args[i].value)
    return out


def runtime_strings() -> set[str]:
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from openbroadcast import i18n
    from openbroadcast.audio.samples import SCENES
    from openbroadcast.core import catalog, models
    from openbroadcast.core.engine import Engine
    from openbroadcast.core.state import StateStore
    from openbroadcast.ui import theme
    from openbroadcast.ui.dialogs import ModelsDialog, SpeakerTestDialog, WalkthroughDialog
    from openbroadcast.ui.main_window import MainWindow
    tr = i18n.tr
    for e in catalog.EFFECTS:
        for t in (e.label, e.description, e.guidance, *e.badges):
            if t:
                tr(t)
        for p in e.params:
            tr(p.label or p.name)
            tr(p.description)
            for v in p.enum or []:
                if isinstance(v, str):
                    tr(v.capitalize())
    for title, desc in catalog.GROUP_LABELS.values():
        tr(title), tr(desc)
    for lab, desc in catalog.STUDIO_VOICE_PROFILE_LABELS.values():
        tr(lab), tr(desc)
    for m in models.MODELS.values():
        tr(m.purpose)
    for s in SCENES:
        tr(s)
    from openbroadcast.ui.files_page import STATUS_TEXT
    for v in STATUS_TEXT.values():
        tr(v)
    for t in ("Camera effects", "Microphone effects", "Speaker effects", "On", "Off", "default", "skipped"):
        tr(t)
    e = Engine(StateStore(ROOT / "build" / "i18n_state.json", autosave=False), enable_audio=False, enable_video=False)
    e.state.update_settings(show_walkthrough=False, gateway_enabled=False, setup_completed=True)
    w = MainWindow(e, start_minimized=True)
    for i in range(3):
        w.go(i)
    w.live._tick()
    c = theme.palette("dark")
    d = WalkthroughDialog(e, c)
    for _ in range(4):
        d._go(1)
    ModelsDialog(c)
    SpeakerTestDialog(e, c).close()
    import os as _os
    from openbroadcast.ui.setup_wizard import SetupWizard
    for vendor in ("amd", "nvidia", "none"):          # every variant of the setup's pages
        _os.environ["OPENBROADCAST_GPU_VENDOR"] = vendor
        sw = SetupWizard(e, c)
        sw.mode_group.buttons()[2].setChecked(True)    # open models: the check page without a worker
        for _ in range(3):
            sw._go(1)
        sw._poll_check()
        sw.reject()
    _os.environ.pop("OPENBROADCAST_GPU_VENDOR", None)
    from openbroadcast.ui.validation_dialog import ValidationDialog
    vd = ValidationDialog(e, c)
    vd._done()
    vd.reject()
    from openbroadcast.validation.runner import STATUS_TEXT
    for v in STATUS_TEXT.values():
        tr(v)
    w.hotkeys.stop()
    return i18n.recorded()


JUNK = re.compile(r"(^\W*$|^[\d\s.,:/%×x@fps()-]+$|^/|\\|\.onnx|^https?:|^\d+(\.\d+)?\s*MB)")


def main():
    keys = {k for k in static_strings() | runtime_strings() if k.strip() and not JUNK.search(k)}
    from openbroadcast.branding import APP_NAME, APP_VERSION
    keys.discard(APP_NAME)
    keys.discard(f"{APP_NAME} {APP_VERSION}")
    # drop runtime copies of placeholder templates ("Start OpenBroadcast minimized…" for "Start {app} …")
    templates = [k for k in keys if re.search(r"\{\w+\}", k)]
    pats = [re.compile("^" + re.sub(r"\\\{\w+\\\}", ".+", re.escape(t)) + "$", re.S) for t in templates]
    keys = {k for k in keys if k in templates or not any(p.match(k) for p in pats)}
    # upper-cased badge renderings of existing keys
    keys = {k for k in keys if not (k.isupper() and any(o != k and o.upper() == k for o in keys))}
    out = ROOT / "openbroadcast" / "locales" / "_template.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({k: "" for k in sorted(keys)}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(keys)} strings -> {out}")


if __name__ == "__main__":
    main()
