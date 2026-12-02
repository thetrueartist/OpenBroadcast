"""The first-launch setup: one guided pass that prepares NVIDIA's engine on this computer.

1. This computer: GPU, driver, the bundled compatibility layer, what is already installed.
2. Engine mode: NVIDIA preferred (recommended, experimental), NVIDIA only (strict), open models.
3. Components: finds NVIDIA's runtimes on this computer and checks every file against NVIDIA's pinned
   builds, then starts by itself every permitted step that is still needed: NVIDIA's Video Effects
   and AR packages (downloaded from NVIDIA and checked; once the user accepts the licence NVIDIA's
   installer shows, shown here, the runtime files are unpacked into this user's own folder, with no
   installer run and no administrator rights), NVIDIA's Audio Effects installer on an NVIDIA GPU
   (opened so that it shows NVIDIA's licence and Windows asks for permission), and on an AMD GPU
   AMD's HIP runtime and NVIDIA's nvdisasm. The licence question comes as soon as the first package
   has downloaded; the long downloads continue meanwhile and after. What is set up is checked file
   by file and saved, and downloaded packages are deleted. What cannot be automated, and why, is
   said on the page; the page before says what this page will download.
4. Check: starts the NVIDIA worker and loads NVIDIA's models, showing what runs.

The mode is saved only when the user finishes or picks it; closing the dialog changes nothing.
"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from ..branding import APP_NAME
from ..core import modes
from ..i18n import tr
from ..setup import components, ngc
from ..setup import nvidia_runtimes as nvrt
from .widgets import hline, label

OK, MISSING = "✔", "✖"

#: Raise when the setup can do something a finished earlier setup could not: an NVIDIA mode whose
#: Video Effects or AR runtime is not set up is then offered the setup once more (needs_setup_again).
#: 2: 1.1.3 installs NVIDIA's Video Effects and AR runtimes by itself (1.1.0 and 1.1.1 could not
#: check any runtime, the list of NVIDIA's builds was missing from them).
#: 3: 1.1.4 unpacks them without an installer or administrator rights.
SETUP_REVISION = 3
ERROR_CANCELLED = 1223              # Windows: the user declined the permission prompt


def needs_setup_again(settings: dict) -> bool:
    """A setup finished by an older version, in an NVIDIA mode, without NVIDIA's video runtimes."""
    return (bool(settings.get("setup_completed")) and int(settings.get("setup_revision") or 0) < SETUP_REVISION
            and modes.wants_nvidia(modes.mode(settings))
            and not (settings.get("nvidia_vfx_dir") and settings.get("nvidia_ar_dir")))


def text(s: str, obj: str = "", wrap: bool = True) -> QLabel:
    """A label for text that is already translated or is data (paths, names): not passed to tr()."""
    lb = QLabel(s)
    if obj:
        lb.setObjectName(obj)
    lb.setWordWrap(wrap)
    return lb


class SetupWizard(QDialog):
    progress = Signal(str, int, int)
    finished_task = Signal(str, str)        # task, error ("" when it succeeded)
    verdicts_ready = Signal(object)         # {kind: Verdict or None}
    installer_state = Signal(str)           # what NVIDIA's installer step is doing ("" when none)
    licence_needed = Signal(str, object, object, object)  # kind, licence (text or PDF), Event, answer box
    fallback_needed = Signal(str, str, object, object)   # kind, why our package could not be had, Event, box

    def __init__(self, engine, colors, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.c = colors
        self.setWindowTitle(tr("Set up NVIDIA's engine in {app}", app=APP_NAME))
        self.setMinimumSize(680, 520)
        self._cancel = False
        self._busy = False
        self.report = components.report(engine.state.settings())
        self.verdicts: dict = {}
        self._verified = False
        self._auto_started = False          # the components page starts the setup once by itself
        self._result = ""                   # how the last setup run ended, shown once it is rechecked
        self._closed = False                # the window was closed: nothing new is started
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 22, 26, 18)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.stack.addWidget(self._page_system())
        self.stack.addWidget(self._page_mode())
        self.stack.addWidget(self._page_components())
        self.stack.addWidget(self._page_check())
        row = QHBoxLayout()
        self.dots = label("", "Faint")
        row.addWidget(self.dots)
        row.addStretch(1)
        self.back = QPushButton(tr("Back"))
        self.back.clicked.connect(lambda: self._go(-1))
        self.next = QPushButton(tr("Next"))
        self.next.setObjectName("Primary")
        self.next.clicked.connect(lambda: self._go(1))
        row.addWidget(self.back)
        row.addWidget(self.next)
        lay.addLayout(row)
        self.progress.connect(self._on_progress)
        self.finished_task.connect(self._on_task_done)
        self.verdicts_ready.connect(self._on_verdicts)
        self.installer_state.connect(self._on_installer_state)
        self.licence_needed.connect(self._on_licence_needed)
        self.fallback_needed.connect(self._on_fallback_needed)
        self.licence_prompt = self._licence_dialog      # (kind, text or PDF bytes) -> accepted; tests replace it
        self.ngc_key_prompt = self._ngc_key_dialog      # () -> NGC API key or ""; tests replace it
        #: (kind, why) -> ("ngc", key), ("installer", "") or ("", ""): what to do when our package
        #: cannot be had; the user decides, nothing is chosen for them. Tests replace it.
        self.hosted_fallback_prompt = self._hosted_fallback_dialog
        self._ngc_key = ""                              # this window only: never saved
        self._go(0)

    # -- pages -------------------------------------------------------------------------------------
    def _page(self, title: str, intro: str) -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        wl = QVBoxLayout(w)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.addWidget(label(title, "H1"))
        if intro:
            wl.addWidget(label(intro, "Muted", wrap=True))
        return w, wl

    def _line(self, wl, ok: bool, msg: str) -> None:
        lb = text(f"{OK if ok else MISSING}  {msg}", "EngineNvidia" if ok else "EngineFallback")
        lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
        wl.addWidget(lb)

    def _page_system(self) -> QWidget:
        r = self.report
        w, wl = self._page(tr("This computer"),
                           tr("{app} runs NVIDIA's own Broadcast effect models. On an AMD GPU it does that through "
                              "its built-in compatibility layer, which is experimental until it has been validated "
                              "on AMD hardware. Open models are the alternative.", app=APP_NAME))
        g = r.gpu or {}
        self._line(wl, r.path != "unsupported",
                   tr("GPU: {name} (driver {driver})", name=g.get("name") or tr("none found"),
                      driver=g.get("driver") or "?"))
        path = {"nvidia": tr("NVIDIA GPU: NVIDIA's runtimes run directly"),
                "amd": tr("AMD GPU: NVIDIA's runtimes run through the bundled ZLUDA and translator (experimental)"),
                "unsupported": tr("No NVIDIA or AMD GPU: only open models can run")}[r.path]
        wl.addWidget(text(path, "Muted"))
        if r.path == "amd":
            self._line(wl, r.zluda and r.translator, tr("Compatibility layer (ZLUDA, translator): bundled")
                       if r.zluda and r.translator else tr("Compatibility layer: missing from this installation"))
            self._line(wl, bool(r.hip), tr("AMD HIP runtime: {where}", where=r.hip or tr("not installed yet")))
        for kind in nvrt.KINDS:
            where = r.runtimes.get(kind)
            self._line(wl, bool(where), tr("NVIDIA {name} runtime: found in {where} (checked on the next pages)",
                                           name=nvrt.NAMES[kind], where=where) if where else
                       tr("NVIDIA {name} runtime: not found yet", name=nvrt.NAMES[kind]))
        if r.manifest_error:                       # a broken installation: nothing NVIDIA's can be checked
            self._line(wl, False, r.manifest_error)
        wl.addWidget(text(tr("Free space: {gb} GB", gb=r.free_gb), "Faint"))
        wl.addStretch(1)
        return w

    def _page_mode(self) -> QWidget:
        w, wl = self._page(tr("Engine mode"), tr("You can change this at any time in Settings."))
        self.mode_group = QButtonGroup(self)
        cur = modes.mode(self.engine.state.settings()) or modes.NVIDIA_PREFERRED
        texts = {
            modes.NVIDIA_PREFERRED: tr("NVIDIA's original model for every effect NVIDIA provides. Effects NVIDIA "
                                       "does not provide, or that cannot run, use open models, and each effect "
                                       "says which engine runs it. Recommended."),
            modes.NVIDIA_ONLY: tr("For testing NVIDIA's engine: never an open model. An effect NVIDIA's runtime "
                                  "cannot run shows the failure and its details instead of processing."),
            modes.OPEN_ONLY: tr("OpenBroadcast's open models only; NVIDIA's runtime is not used."),
        }
        for m in modes.MODES:
            rb = QRadioButton(modes.label(m))
            rb.setProperty("mode", m)
            rb.setChecked(m == cur)
            self.mode_group.addButton(rb)
            wl.addWidget(rb)
            d = label(texts[m], "Faint", wrap=True)
            d.setContentsMargins(26, 0, 0, 8)
            wl.addWidget(d)
        wl.addWidget(hline())
        for n in self._next_notes():
            wl.addWidget(text(n, "Faint"))
        wl.addStretch(1)
        return w

    def _next_notes(self) -> list[str]:
        """Said before Next: what the components page then does by itself, and NVIDIA's licence."""
        if self.report.path == "amd":
            return [
                tr("With an NVIDIA mode, the next page sets up NVIDIA's engine by itself: it downloads NVIDIA's "
                   "Video Effects and AR packages (2.1 GB) from NVIDIA, and NVIDIA's Audio Effects runtime (1.1 GB, "
                   "NVIDIA's files unmodified) from {app}'s own releases with no NVIDIA account, shows you NVIDIA's "
                   "licence and, once you accept it, unpacks only the runtime files into {app}'s own folder: no "
                   "installer runs and nothing asks for administrator rights. It also downloads nvdisasm (50 MB) "
                   "from NVIDIA and, if it is not installed, AMD's HIP runtime (3.2 GB) from AMD. Every download and "
                   "every file is checked against its pinned SHA-256, and the downloads are deleted once they are "
                   "unpacked. Stop on that page pauses it.", app=APP_NAME),
                tr("Licence (not something {app} can change, and not changed by accepting anything here): NVIDIA "
                   "licenses its Audio Effects, Video Effects and AR runtimes, and nvdisasm, for systems with NVIDIA "
                   "GPUs, and its licence prohibits replacing their CUDA libraries and translating their GPU code for "
                   "other hardware. Running them on this AMD GPU is outside NVIDIA's licence; whether you may do it "
                   "depends on your circumstances and local law. Details: docs/licensing.md.", app=APP_NAME),
            ]
        if self.report.path == "nvidia":
            return [tr("With an NVIDIA mode, the next page downloads what is missing and checks it against its "
                       "pinned SHA-256: NVIDIA's Video Effects and AR packages from NVIDIA, and NVIDIA's Audio Effects "
                       "runtime (NVIDIA's files unmodified) from {app}'s own releases. Once you accept NVIDIA's "
                       "licence they are unpacked into {app}'s own folder: no installer, no administrator rights and "
                       "no NVIDIA account.", app=APP_NAME)]
        return []

    def _page_components(self) -> QWidget:
        r = self.report
        w, wl = self._page(tr("Components"), "")
        self.comp_rows: dict[str, QLabel] = {}

        def comp_row(key: str, title: str, initial: str, chooser=None) -> None:
            hr = QHBoxLayout()
            name = text(title, "H3", wrap=False)
            name.setMinimumWidth(190)
            hr.addWidget(name)
            lb = text(initial, "Muted")
            lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.comp_rows[key] = lb
            hr.addWidget(lb, 1)
            if chooser:
                b = QPushButton(tr("Choose…"))
                b.clicked.connect(chooser)
                hr.addWidget(b)
            wl.addLayout(hr)

        if r.path == "amd":
            comp_row("hip", tr("AMD HIP runtime"), r.hip or tr("not installed"))
            comp_row("nvdisasm", "nvdisasm", r.nvdisasm or tr("not installed"), self._choose_nvdisasm)
        for kind in nvrt.KINDS:
            comp_row(kind, f"NVIDIA {nvrt.NAMES[kind]}", tr("looking…"), lambda _=False, k=kind: self._choose_runtime(k))
        wl.addWidget(hline())
        self.plan_label = text("", "Muted")
        wl.addWidget(self.plan_label)
        hr = QHBoxLayout()
        self.auto_btn = QPushButton(tr("Set up automatically"))
        self.auto_btn.setObjectName("Primary")
        self.auto_btn.setEnabled(False)
        self.auto_btn.clicked.connect(self._auto_clicked)
        hr.addWidget(self.auto_btn)
        self.status = text("", "Faint")
        hr.addWidget(self.status, 1)
        wl.addLayout(hr)
        self.bar = QProgressBar()
        self.bar.hide()
        wl.addWidget(self.bar)
        self.installer_label = text("", "EngineNvidia")
        self.installer_label.hide()
        wl.addWidget(self.installer_label)
        wl.addWidget(hline())
        notes = self._next_notes()
        if r.path == "amd":
            notes.append(
                tr("Audio Effects: NVIDIA's Audio Effects installer only installs on NVIDIA RTX GPUs, and the setup "
                   "does not use it. It downloads NVIDIA's public Audio Effects runtime (1.6.1.2) from {app}'s own "
                   "releases instead: NVIDIA's files, unmodified and "
                   "checked one by one against NVIDIA's build, with NVIDIA's licence. No NVIDIA account or key is "
                   "needed. If that package cannot be downloaded, the setup asks whether to use NVIDIA's NGC catalog "
                   "with your own NGC API key instead. NVIDIA's Studio Voice models need NVIDIA AI Enterprise and are "
                   "not set up.", app=APP_NAME))
        for n in notes:
            wl.addWidget(text(n, "Faint"))
        wl.addStretch(1)
        return w

    def _page_check(self) -> QWidget:
        w, wl = self._page(tr("Check"), tr("Starts NVIDIA's engine with what is set up and loads its models. "
                                          "The first start on an AMD GPU translates and compiles NVIDIA's GPU "
                                          "code, which can take several minutes; later starts use the cache."))
        self.check_lines = text("", "Muted")
        self.check_lines.setTextInteractionFlags(Qt.TextSelectableByMouse)
        wl.addWidget(self.check_lines)
        wl.addStretch(1)
        return w

    # -- actions -----------------------------------------------------------------------------------
    def _vendor(self) -> str:
        return self.report.path if self.report.path in ("nvidia", "amd") else ""

    def _verify_all(self, folders: dict | None = None) -> None:
        """Find and check NVIDIA's runtimes in the background (hashing takes a while the first time;
        later runs reuse the remembered results). A verified runtime in a folder other users could
        change is copied into this user's data folder, hashed again as it is copied, and the copy
        is used (nvidia_runtimes.secure). `folders` checks only the given {kind: folder}."""
        if self._busy or self._closed:
            return
        self._cancel = False                # a Stop ended the setup steps, not this check
        self._set_busy(True)
        self.status.setText(tr("Checking NVIDIA's runtimes on this computer…"))
        settings = self.engine.state.settings()
        emit = lambda what, n, t: self.progress.emit(what, n, t)   # noqa: E731

        def work():
            out = {}
            for kind in (folders or nvrt.KINDS):
                try:
                    if folders:
                        v = nvrt.verify(kind, folders[kind], emit, lambda: self._cancel)
                    else:
                        v = nvrt.best(kind, settings, emit, lambda: self._cancel)
                    if v is not None and v.usable:
                        v = nvrt.secure(kind, v, emit, lambda: self._cancel)
                    out[kind] = v
                except Exception as e:  # noqa: BLE001
                    out[kind] = nvrt.Verdict(kind, "", nvrt.UNKNOWN, detail=f"{type(e).__name__}: {e}")
            self.verdicts_ready.emit(out)
        threading.Thread(target=work, name="setup-verify", daemon=True).start()

    def _on_verdicts(self, out: dict) -> None:
        self._set_busy(False)
        self._verified = True
        self.bar.hide()
        self.status.setText(self._result)
        self.verdicts.update(out)
        self._apply_verdicts()
        self._refresh_rows()
        if not self._auto_started and self._plan() and self.stack.currentIndex() == 2:
            self._auto_setup()                  # nothing to press: the previous page said what follows

    def _apply_verdicts(self) -> None:
        """Use every runtime that proved genuine and sits where no other user can change it. A folder
        the user set that did not prove genuine is replaced only by one that did; it is never
        cleared silently."""
        from ..nvidia import resolved_trusted
        s = {}
        for kind, v in self.verdicts.items():
            p = resolved_trusted(v.path) if v is not None and v.usable else None    # saved resolved
            if p is not None and self.engine.state.setting(f"nvidia_{kind}_dir") != str(p):
                s[f"nvidia_{kind}_dir"] = str(p)
        if s:
            self.engine.state.update_settings(**s)

    def _verdict_text(self, kind: str) -> str:
        v = self.verdicts.get(kind)
        if v is None:
            if nvrt.hosted_available(kind):
                return tr("not on this computer: the setup downloads NVIDIA's runtime, unmodified, from {app}'s "
                          "releases (no NVIDIA account needed)", app=APP_NAME)
            if nvrt.ngc_available(kind):
                return tr("not on this computer: the setup gets it from NVIDIA's NGC catalog with your NGC API key")
            if kind in nvrt.GPU_GATED and self._vendor() != "nvidia":
                return tr("not on this computer; NVIDIA's installer for it only installs on NVIDIA RTX GPUs")
            return tr("not on this computer")
        if v.status == nvrt.VERIFIED:
            line = f"{OK} " + tr("{version} ({build}), every file verified: {path}", version=v.version,
                                 build=v.build, path=v.path)
            if v.missing_models:
                line += "\n" + tr("Models missing from it: {names}", names=", ".join(v.missing_models))
            return line
        return f"{MISSING} " + tr("not used: {detail} ({path})", detail=v.detail, path=v.path)

    def _plan(self) -> list[str]:
        """What is still needed, NVIDIA's installers first: they are the only steps that ask the user
        anything, so their questions come before the long downloads that need no one."""
        r, steps = self.report, []
        if r.path in ("amd", "nvidia"):
            for kind in nvrt.KINDS:
                v = self.verdicts.get(kind)
                if not (v and v.usable) and (nvrt.installable(kind, self._vendor())[0] or nvrt.hosted_available(kind)
                                             or nvrt.ngc_available(kind)):
                    steps.append(kind)
        if r.path == "amd":
            if not r.nvdisasm:
                steps.append("nvdisasm")
            if not r.hip:
                steps.append("hip")
        return steps

    def _refresh_rows(self) -> None:
        r = self.report
        if "hip" in self.comp_rows:
            self.comp_rows["hip"].setText(f"{OK} {r.hip}" if r.hip else tr("not installed"))
        if "nvdisasm" in self.comp_rows:
            self.comp_rows["nvdisasm"].setText(f"{OK} {r.nvdisasm}" if r.nvdisasm else tr("not installed"))
        for kind in nvrt.KINDS:
            self.comp_rows[kind].setText(self._verdict_text(kind) if self._verified else tr("looking…"))
        steps = self._plan()
        names = {"hip": tr("AMD HIP runtime"), "nvdisasm": "nvdisasm",
                 **{k: tr("NVIDIA {name} runtime", name=nvrt.NAMES[k])
                    if nvrt.extractable(k) or nvrt.hosted_available(k) else
                    tr("NVIDIA {name} from NGC", name=nvrt.NAMES[k]) if nvrt.ngc_available(k) else
                    tr("NVIDIA {name} installer", name=nvrt.NAMES[k]) for k in nvrt.KINDS}}
        if not self._verified:
            self.plan_label.setText("")
        elif steps:
            self.plan_label.setText(tr("Still needed: {items}", items=", ".join(names[x] for x in steps)))
        else:
            self.plan_label.setText(tr("Nothing else can be set up automatically on this computer."))
        if not self._running:
            self.auto_btn.setText(tr("Set up automatically"))
            self.auto_btn.setEnabled(self._verified and bool(steps) and not self._busy)

    _running = False                         # the setup steps are running (the button stops them)

    def _set_busy(self, busy: bool) -> None:
        """While something runs the page cannot be left (Stop, or closing the window, ends it)."""
        self._busy = busy
        self.back.setEnabled(not busy and self.stack.currentIndex() > 0)
        self.next.setEnabled(not busy)

    def _auto_clicked(self) -> None:
        if self._running:
            self._cancel = True
            self.auto_btn.setEnabled(False)
            self.status.setText(tr("Stopping… An NVIDIA installer that is open finishes first."))
        else:
            self._auto_setup()

    def _auto_setup(self) -> None:
        """Every step still needed, at once: one thread downloads (NVIDIA's installers first, then
        nvdisasm and HIP) while another opens each NVIDIA installer as soon as it has downloaded and
        waits for it, so the user answers NVIDIA's licence and Windows' prompt early and the long
        downloads need no one. install() checks each installer's SHA-256 again just before it opens."""
        steps = self._plan()
        if not steps or self._busy:
            return
        self._auto_started = True
        self._cancel = False
        self._result = ""
        self._running = True
        self._set_busy(True)
        self.auto_btn.setText(tr("Stop"))
        self.auto_btn.setEnabled(True)
        self.bar.show()
        vendor = self._vendor()
        cancelled = lambda: self._cancel                            # noqa: E731
        emit = lambda what, n, t: self.progress.emit(what, n, t)   # noqa: E731
        installers = [s for s in steps if s in nvrt.KINDS]
        tools = [s for s in steps if s not in nvrt.KINDS]
        errors: list[str] = []
        # how each NVIDIA runtime arrives: unpacked from NVIDIA's package, from our release (NVIDIA's
        # files, unmodified), from NGC, or NVIDIA's installer
        routes = {k: "package" if nvrt.extractable(k) else "hosted" if nvrt.hosted_available(k)
                  else "ngc" if nvrt.ngc_available(k) else "installer" for k in installers}
        if "ngc" in routes.values() and not self._ngc_key:
            self._ngc_key = (self.ngc_key_prompt() or "").strip()
        if not self._ngc_key:
            for k in [k for k, r in routes.items() if r == "ngc"]:
                if nvrt.installable(k, vendor)[0]:
                    routes[k] = "installer"            # an NVIDIA GPU: NVIDIA's installer instead
                else:
                    installers.remove(k)
                    del routes[k]
                    errors.append(tr("NVIDIA {name}: no NGC API key was given, so it was not set up",
                                     name=nvrt.NAMES[k]))
        key = self._ngc_key
        ready = {k: threading.Event() for k in installers}
        failed: set[str] = set()
        unavailable: dict[str, str] = {}        # kind -> why our package could not be downloaded

        def describe(step: str, e: Exception) -> str:
            name = f"NVIDIA {nvrt.NAMES[step]}" if step in nvrt.KINDS else step       # product names
            if getattr(e, "winerror", None) == ERROR_CANCELLED:
                return tr("{name}: Windows' permission prompt was declined, so NVIDIA's installer did not run",
                          name=name)
            if isinstance(e, ngc.NgcError):
                return f"{name}: {e}"
            return f"{name}: {type(e).__name__}: {e}"

        def downloads():
            try:
                for k in installers:
                    try:
                        if routes[k] == "hosted":
                            nvrt.fetch_hosted_package(k, emit, cancelled)
                        elif routes[k] == "ngc":
                            nvrt.fetch_ngc_package(k, key, emit, cancelled)
                        else:
                            nvrt.fetch_installer(k, emit, cancelled)
                    except components.Cancelled:
                        raise
                    except Exception as e:  # noqa: BLE001
                        if routes[k] == "hosted":
                            unavailable[k] = str(e)        # the user chooses what instead
                        else:
                            failed.add(k)
                            errors.append(describe(k, e))
                    finally:
                        ready[k].set()
                for step in tools:
                    try:
                        if step == "hip":
                            dest = components.install_hip(emit, cancelled)
                            self.engine.state.update_settings(hip_dir=str(dest))
                        elif step == "nvdisasm":
                            exe = nvrt.install_nvdisasm(emit, cancelled)
                            self.engine.state.update_settings(nvdisasm_path=str(exe))
                    except components.Cancelled:
                        raise
                    except Exception as e:  # noqa: BLE001
                        errors.append(describe(step, e))
            except components.Cancelled:
                errors.append(tr("stopped; downloads resume where they stopped next time"))
            finally:
                for ev in ready.values():
                    ev.set()

        def licence_ok(k: str, licence, lic: str) -> bool:
            """The licence was accepted before (by its id: the same agreement in another package), or
            is accepted now."""
            accepted = dict(self.engine.state.setting("nvidia_licences_accepted") or {})
            if lic in accepted:
                return True
            self.installer_state.emit(tr("NVIDIA's licence for {name} is shown: accept it to set it up.",
                                         name=nvrt.NAMES[k]))
            if not self._ask_licence(k, licence):
                errors.append(tr("NVIDIA {name}: NVIDIA's licence was not accepted, so it was not set up",
                                 name=nvrt.NAMES[k]))
                return False
            accepted[lic] = time.strftime("%Y-%m-%d")
            self.engine.state.update_settings(nvidia_licences_accepted=accepted)
            return True

        def stepper(name: str, ours: bool = False):
            shown = [-1]

            def step(what: str, n: int, total: int) -> None:
                pct = int(100 * n / total) if total else 0
                if pct != shown[0]:
                    shown[0] = pct
                    self.installer_state.emit(
                        (tr("Checking {app}'s {name} package: {pct}%", app=APP_NAME, name=name, pct=pct) if ours else
                         tr("Checking NVIDIA's {name} package: {pct}%", name=name, pct=pct))
                        if what.startswith("checking")
                        else tr("Unpacking NVIDIA's {name} runtime into {app}'s folder: {pct}%", name=name,
                                pct=pct, app=APP_NAME))
            return step

        def from_release(k: str) -> None:
            """Our package of NVIDIA's unmodified runtime: NVIDIA's licence from it, then every file
            out of it against NVIDIA's pinned build."""
            name = nvrt.NAMES[k]
            licence_text, lic = nvrt.hosted_licence(k)
            if not licence_ok(k, licence_text, lic):
                return
            v = nvrt.install_from_hosted(k, stepper(name, ours=True), cancelled)
            if not v.usable:
                errors.append(tr("NVIDIA {name}: the unpacked runtime did not check out ({detail})", name=name,
                                 detail=v.detail or v.status))

        def from_ngc(k: str, key: str) -> None:
            name = nvrt.NAMES[k]
            pdf, lic = nvrt.ngc_licence(k)
            if not licence_ok(k, pdf, lic):
                return
            v = nvrt.install_from_ngc(k, key, stepper(name), cancelled)
            if not v.usable:
                errors.append(tr("NVIDIA {name}: the unpacked runtime did not check out ({detail})", name=name,
                                 detail=v.detail or v.status))

        def unpack(k: str) -> None:
            name = nvrt.NAMES[k]
            licence_text, lic = nvrt.licence(k)
            if not licence_ok(k, licence_text, lic):
                return
            shown = [-1]

            def step(what: str, n: int, total: int) -> None:
                pct = int(100 * n / total) if total else 0
                if pct != shown[0]:
                    shown[0] = pct
                    self.installer_state.emit(
                        tr("Checking NVIDIA's {name} package: {pct}%", name=name, pct=pct) if what.startswith("checking")
                        else tr("Unpacking NVIDIA's {name} runtime into {app}'s folder: {pct}%", name=name,
                                pct=pct, app=APP_NAME))
            v = nvrt.extract(k, step, cancelled)
            if not v.usable:
                errors.append(tr("NVIDIA {name}: the unpacked runtime did not check out ({detail})", name=name,
                                 detail=v.detail or v.status))

        def installer(k: str) -> None:
            self.installer_state.emit(tr("NVIDIA's {name} installer is open: accept NVIDIA's licence and "
                                         "Windows' permission prompt in it. {app} continues when it closes.",
                                         name=nvrt.NAMES[k], app=APP_NAME))
            v = nvrt.install(k, vendor, None, cancelled)
            if v is None or not v.usable:
                errors.append(tr("NVIDIA {name}: the installer closed without installing it", name=nvrt.NAMES[k]))

        def fallback(k: str) -> None:
            """Our package could not be downloaded: the user is told why and chooses what instead
            (NVIDIA's NGC catalog with their own key, or NVIDIA's installer on an NVIDIA GPU), or
            leaves the runtime out. Nothing else is tried for them."""
            name = nvrt.NAMES[k]
            how, given = self._ask_fallback(k, unavailable[k])
            if how == "ngc" and given:
                self._ngc_key = given                      # this window only: never saved
                self.installer_state.emit(tr("Downloading NVIDIA's {name} package from NVIDIA's NGC catalog; "
                                             "NVIDIA's licence is shown when it has downloaded.", name=name))
                nvrt.fetch_ngc_package(k, given, emit, cancelled)
                from_ngc(k, given)
            elif how == "installer" and nvrt.installable(k, vendor)[0]:
                installer(k)
            else:
                errors.append(tr("NVIDIA {name}: {app}'s package could not be downloaded ({why}), so it was not "
                                 "set up", name=name, app=APP_NAME, why=unavailable[k]))

        def installs():
            for k in installers:
                if len(installers) > 1 or tools:
                    self.installer_state.emit(
                        tr("Downloading NVIDIA's {name} runtime from {app}'s releases; NVIDIA's licence is shown "
                           "when it has downloaded.", name=nvrt.NAMES[k], app=APP_NAME) if routes[k] == "hosted" else
                        tr("Downloading NVIDIA's {name} package; NVIDIA's licence is shown when it has downloaded.",
                           name=nvrt.NAMES[k]) if routes[k] in ("package", "ngc") else
                        tr("Downloading NVIDIA's {name} installer; it opens when it has downloaded.",
                           name=nvrt.NAMES[k]))
                ready[k].wait()
                if self._cancel:
                    break
                if k in failed:
                    continue
                try:
                    if k in unavailable:
                        fallback(k)
                    elif routes[k] == "hosted":
                        from_release(k)
                    elif routes[k] == "package":
                        unpack(k)
                    elif routes[k] == "ngc":
                        from_ngc(k, key)
                    else:
                        installer(k)
                except components.Cancelled:
                    break
                except Exception as e:  # noqa: BLE001
                    errors.append(describe(k, e))
            self.installer_state.emit("")

        def work():
            threads = [threading.Thread(target=f, name=f"setup-{f.__name__}", daemon=True)
                       for f in (downloads, installs)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.finished_task.emit("auto", "; ".join(dict.fromkeys(errors)))
        threading.Thread(target=work, name="setup-auto", daemon=True).start()

    def _licence_view(self, parent, licence) -> QWidget:
        """The licence text, or NVIDIA's PDF shown as NVIDIA ships it (Qt's PDF viewer; if that is not
        available, the PDF opens in the computer's PDF viewer)."""
        if isinstance(licence, str):
            body = QPlainTextEdit(licence)
            body.setReadOnly(True)
            return body
        try:
            from PySide6.QtCore import QBuffer, QByteArray, QIODevice
            from PySide6.QtPdf import QPdfDocument
            from PySide6.QtPdfWidgets import QPdfView
            buf = QBuffer(parent)
            buf.setData(QByteArray(bytes(licence)))
            buf.open(QIODevice.ReadOnly)
            doc = QPdfDocument(parent)
            doc.load(buf)
            view = QPdfView(parent)
            view.setDocument(doc)
            view.setPageMode(QPdfView.PageMode.MultiPage)
            view.setZoomMode(QPdfView.ZoomMode.FitToWidth)
            return view
        except Exception:  # noqa: BLE001
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            path = nvrt.private_dir("licences") / "NVIDIA-licence.pdf"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bytes(licence))
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
            return text(tr("NVIDIA's licence is open in your PDF viewer: {path}", path=str(path)), "Muted")

    def _ngc_key_dialog(self) -> str:
        """NVIDIA distributes Audio Effects without an installer to signed-in NGC accounts: ask for the
        user's NGC API key once. It is used for this setup only and never saved."""
        return self._ngc_dialog("", False)[1]

    def _hosted_fallback_dialog(self, kind: str, why: str) -> tuple[str, str]:
        """Our package could not be downloaded: say why, and offer NVIDIA's NGC catalog (the user's own
        key) and, on an NVIDIA GPU, NVIDIA's installer. Leaving the runtime out is always offered."""
        return self._ngc_dialog(tr("{app}'s package of NVIDIA's {name} runtime could not be downloaded: {why}. "
                                   "You can get the runtime from NVIDIA instead, or leave it out and run the "
                                   "setup again later.", app=APP_NAME, name=nvrt.NAMES[kind], why=why),
                                nvrt.installable(kind, self._vendor())[0])

    def _ngc_dialog(self, why: str, installer: bool) -> tuple[str, str]:
        """("ngc", key) once a key is given and Continue pressed, ("installer", "") for NVIDIA's
        installer (offered when `installer`), ("", "") otherwise."""
        d = QDialog(self)
        d.setWindowTitle(tr("NVIDIA NGC API key"))
        d.resize(620, 400 if why else 360)
        lay = QVBoxLayout(d)
        if why:
            lay.addWidget(text(why, "Muted"))
        lay.addWidget(text(tr(
            "NVIDIA distributes its Audio Effects runtime without an installer and without a GPU check through its "
            "NGC catalog, to NVIDIA accounts. A free NVIDIA Developer Program account is enough for the effects "
            "{app} uses. To get a key: sign in at ngc.nvidia.com, open Setup (or Account Settings) › API Keys, and "
            "choose Generate Personal Key with the NGC Catalog service.", app=APP_NAME), "Muted"))
        lay.addWidget(text(tr(
            "{app} sends the key only to NVIDIA (api.ngc.nvidia.com), uses it for this setup only and does not "
            "save it. NVIDIA licenses software it provides through its Developer Program for evaluation, "
            "development and testing, not production use (Product-Specific Terms for NVIDIA AI Products, "
            "§1.2.6); NVIDIA AI Enterprise covers production use.", app=APP_NAME), "Faint"))
        field = QLineEdit()
        field.setEchoMode(QLineEdit.Password)
        field.setPlaceholderText("nvapi-…")
        lay.addWidget(field)
        lay.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        skip = QPushButton(tr("Skip Audio Effects"))
        go = QPushButton(tr("Continue"))
        go.setObjectName("Primary")
        skip.clicked.connect(d.reject)
        go.clicked.connect(d.accept)
        row.addWidget(skip)
        chosen = [""]
        if installer:
            inst = QPushButton(tr("Open NVIDIA's installer"))
            inst.clicked.connect(lambda: (chosen.__setitem__(0, "installer"), d.accept()))
            row.addWidget(inst)
        row.addWidget(go)
        lay.addLayout(row)
        ok = d.exec() == QDialog.Accepted
        key = field.text().strip() if ok and not chosen[0] else ""
        field.clear()
        if chosen[0] == "installer":
            return "installer", ""
        return ("ngc", key) if key else ("", "")

    def _on_installer_state(self, what: str) -> None:
        self.installer_label.setText(what)
        self.installer_label.setVisible(bool(what))

    def _ask_licence(self, kind: str, licence_text: str) -> bool:
        """From a setup thread: show NVIDIA's licence on the interface thread and wait for the answer
        (no answer, when the setup is stopped or closed meanwhile)."""
        ev, box = threading.Event(), {}
        self.licence_needed.emit(kind, licence_text, ev, box)
        while not ev.wait(0.2):
            if self._cancel:
                return False
        return bool(box.get("ok"))

    def _on_licence_needed(self, kind: str, licence_text: str, ev, box) -> None:
        try:
            box["ok"] = bool(self.licence_prompt(kind, licence_text))
        finally:
            ev.set()

    def _ask_fallback(self, kind: str, why: str) -> tuple[str, str]:
        """From a setup thread: ask on the interface thread what to do instead of our package."""
        ev, box = threading.Event(), {}
        self.fallback_needed.emit(kind, why, ev, box)
        while not ev.wait(0.2):
            if self._cancel:
                return "", ""
        return box.get("answer") or ("", "")

    def _on_fallback_needed(self, kind: str, why: str, ev, box) -> None:
        try:
            how, key = self.hosted_fallback_prompt(kind, why)
            box["answer"] = (str(how or ""), str(key or ""))
        finally:
            ev.set()

    def _licence_dialog(self, kind: str, licence) -> bool:
        names = " and ".join(nvrt.NAMES[k] for k in nvrt.KINDS
                             if nvrt.extractable(k) or nvrt.hosted_available(k) or nvrt.ngc_available(k)) \
            or nvrt.NAMES[kind]
        d = QDialog(self)
        d.setWindowTitle(tr("NVIDIA's licence"))
        d.resize(760, 640)
        lay = QVBoxLayout(d)
        lay.addWidget(text(tr("NVIDIA's {names} packages come with this licence: it is the text NVIDIA's installer "
                              "shows. Accept it to unpack the runtime into {app}'s own folder; Decline sets up "
                              "nothing from them. Accepting it here does not change what it allows (see the Engine "
                              "mode page).", names=names, app=APP_NAME), "Muted"))
        lay.addWidget(self._licence_view(d, licence), 1)
        row = QHBoxLayout()
        row.addStretch(1)
        no = QPushButton(tr("Decline"))
        yes = QPushButton(tr("Accept"))
        yes.setObjectName("Primary")
        no.clicked.connect(d.reject)
        yes.clicked.connect(d.accept)
        row.addWidget(no)
        row.addWidget(yes)
        lay.addLayout(row)
        return d.exec() == QDialog.Accepted

    def _on_progress(self, what: str, n: int, total: int) -> None:
        if total:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * n / total))
            self.status.setText(f"{what}: {n / 1e6:,.0f} / {total / 1e6:,.0f} MB")
        else:
            self.bar.setRange(0, 0)
            self.status.setText(what if not n else f"{what}: {n}")
        if not self.bar.isVisible():
            self.bar.show()

    def _on_task_done(self, task: str, error: str) -> None:
        if self._closed:
            return
        self._running = False
        self._set_busy(False)
        self.bar.hide()
        self.installer_label.hide()
        self.auto_btn.setText(tr("Set up automatically"))
        self.auto_btn.setEnabled(False)
        self.report = components.report(self.engine.state.settings())
        self._result = error or tr("Done.")
        self._verified = False
        self._verify_all()                  # finds, checks and saves what was installed

    def _choose_runtime(self, kind: str) -> None:
        if self._busy:
            return
        d = QFileDialog.getExistingDirectory(self, tr("Choose the folder"))
        if d:
            self._verify_all({kind: d})

    def _choose_nvdisasm(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, tr("Choose nvdisasm"), "", "nvdisasm (nvdisasm*)")
        if f:
            self.engine.state.update_settings(nvdisasm_path=f)
            self.report = components.report(self.engine.state.settings())
            self._refresh_rows()

    def _chosen_mode(self) -> str:
        b = self.mode_group.checkedButton()
        return b.property("mode") if b else modes.NVIDIA_PREFERRED

    def _start_check(self) -> None:
        """Save the mode (runtimes and tools were saved as they were verified or installed) and watch
        the worker come up."""
        s = {"inference_mode": self._chosen_mode()}
        if self.report.nvdisasm and not self.engine.state.setting("nvdisasm_path"):
            s["nvdisasm_path"] = self.report.nvdisasm
        self.engine.state.update_settings(**s)
        self._check_started = time.monotonic()
        self._poll_check()

    def _poll_check(self) -> None:
        if self.stack.currentIndex() != 3:
            return
        m = self._chosen_mode()
        if not modes.wants_nvidia(m):
            self.check_lines.setText(tr("Open models only: nothing to check."))
            return
        st = self.engine.nvidia.status()
        dev = st.get("device") or {}
        lines = [tr("NVIDIA engine: {state} ({detail})", state=st["state"], detail=st["detail"])]
        if st.get("via"):
            lines.append(tr("Started: {via}", via=st["via"]))
        if dev.get("name"):
            lines.append(tr("Device seen through CUDA: {name}, {mb} MB, compute capability {cc}",
                            name=dev["name"], mb=dev.get("memory_mb", "?"), cc=dev.get("compute_capability", "?")))
        elif dev.get("error"):
            lines.append(tr("CUDA driver: {error}", error=dev["error"]))
        if st["state"] == "ready":
            lines.append(tr("Ready. Turn on an effect: its card says which engine runs it. Settings › Hardware "
                            "test measures and checks everything on this GPU."))
        self.check_lines.setText("\n".join(lines))
        if st["state"] not in ("ready", "failed"):
            QTimer.singleShot(1000, self._poll_check)

    # -- navigation --------------------------------------------------------------------------------
    def _go(self, d: int) -> None:
        if self._busy and d:
            return
        i = self.stack.currentIndex() + d
        if d > 0 and self.stack.currentIndex() == 1 and self._chosen_mode() == modes.OPEN_ONLY:
            i = 3                                   # nothing to set up for open models
        if d < 0 and self.stack.currentIndex() == 3 and self._chosen_mode() == modes.OPEN_ONLY:
            i = 1
        if i >= self.stack.count():
            self.engine.state.update_settings(setup_completed=True, setup_revision=SETUP_REVISION)
            self.accept()
            return
        i = max(0, i)
        self.stack.setCurrentIndex(i)
        if i == 2 and not self._verified:
            self._verify_all()
        if i == 3:
            self._start_check()
        self.back.setEnabled(i > 0 and not self._busy)
        self.next.setEnabled(not self._busy)
        self.next.setText(tr("Finish") if i == self.stack.count() - 1 else tr("Next"))
        self.dots.setText("  ".join("●" if k == i else "○" for k in range(self.stack.count())))

    def reject(self) -> None:          # closing mid-download stops it; nothing else is changed
        self._cancel = True
        self._closed = True
        super().reject()
