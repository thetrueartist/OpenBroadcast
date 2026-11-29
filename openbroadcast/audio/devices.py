"""Audio device enumeration and virtual-device discovery/creation."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Optional

from ..branding import APP_ID, APP_NAME
from ..core.log import get_logger

log = get_logger("audio.devices")

try:
    import sounddevice as sd
except Exception as e:  # noqa: BLE001  (PortAudio missing)
    sd = None
    log.warning("sounddevice unavailable: %s", e)

# Name fragments of common virtual audio cables (Windows / macOS / Linux)
VIRTUAL_PLAYBACK_HINTS = ["cable input", "cable-a input", "cable-b input", "voicemeeter input", "voicemeeter aux input",
                          "voicemeeter vaio3 input", "virtual audio", "vb-audio", "hi-fi cable input",
                          "blackhole", "virtual cable", APP_ID, APP_NAME.lower()]
VIRTUAL_CAPTURE_HINTS = ["cable output", "cable-a output", "cable-b output", "voicemeeter output",
                         "voicemeeter aux output", "hi-fi cable output", "virtual audio", "vb-audio",
                         "blackhole", "virtual cable", APP_ID, APP_NAME.lower(), "monitor of"]

LINUX_MIC_SINK = f"{APP_ID}_mic_sink"
LINUX_MIC_SOURCE = f"{APP_ID}_mic"
LINUX_SPEAKER_SINK = f"{APP_ID}_speaker"


@dataclass
class AudioDevice:
    id: str
    name: str
    kind: str  # input | output
    index: int = -1  # sounddevice index, -1 for pulse devices
    hostapi: str = ""
    channels: int = 2
    samplerate: float = 48000.0
    is_default: bool = False
    is_virtual: bool = False
    pulse_name: str = ""  # Linux: pulse/pipewire node name
    extra: dict = field(default_factory=dict)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("extra", None)
        return d


def _stable_id(kind: str, name: str) -> str:
    h = hashlib.sha1(f"{kind}:{name}".encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32]
    return f"{'mic' if kind == 'input' else 'spk'}-{slug}-{h}"


def _is_virtual(name: str, kind: str) -> bool:
    n = name.lower()
    hints = VIRTUAL_CAPTURE_HINTS if kind == "input" else VIRTUAL_PLAYBACK_HINTS
    return any(h in n for h in hints)


# ------------------------------------------------------------------ pulse
def _pactl() -> Optional[str]:
    return shutil.which("pactl") if sys.platform.startswith("linux") else None


def _pactl_json(kind: str) -> list[dict]:
    exe = _pactl()
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "-f", "json", "list", kind], capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return json.loads(out.stdout)
    except Exception as e:  # noqa: BLE001
        log.debug("pactl json failed: %s", e)
    return []


def _pulse_devices(kind: str) -> list[AudioDevice]:
    items = _pactl_json("sources" if kind == "input" else "sinks")
    default = ""
    exe = _pactl()
    if exe:
        try:
            r = subprocess.run([exe, "get-default-source" if kind == "input" else "get-default-sink"],
                               capture_output=True, text=True, timeout=3)
            default = r.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    devs = []
    for it in items:
        name = it.get("name", "")
        desc = it.get("description") or name
        if kind == "input" and name.endswith(".monitor") and APP_ID not in name:
            continue
        ch = int((it.get("channel_map") or "front-left,front-right").count(",") + 1)
        devs.append(AudioDevice(id=_stable_id(kind, name), name=desc, kind=kind, hostapi="PulseAudio",
                                channels=ch, samplerate=48000.0, is_default=(name == default),
                                is_virtual=APP_ID in name or _is_virtual(desc, kind), pulse_name=name))
    return devs


# ------------------------------------------------------------- portaudio
def _preferred_hostapi() -> Optional[int]:
    if sd is None:
        return None
    apis = sd.query_hostapis()
    prefs = ["Windows WASAPI"] if sys.platform == "win32" else (
        ["Core Audio"] if sys.platform == "darwin" else ["ALSA"])
    for p in prefs:
        for i, a in enumerate(apis):
            if a["name"] == p:
                return i
    return None


def list_devices(kind: str) -> list[AudioDevice]:
    """List capture (``input``) or playback (``output``) devices."""
    if sys.platform.startswith("linux") and _pactl() and os.environ.get("OPENBROADCAST_NO_PULSE") != "1":
        devs = _pulse_devices(kind)
        if devs:
            return devs
    if sd is None:
        return []
    try:
        all_devs = sd.query_devices()
    except Exception as e:  # noqa: BLE001
        log.warning("query_devices failed: %s", e)
        return []
    api = _preferred_hostapi()
    try:
        default_in, default_out = sd.default.device
    except Exception:  # noqa: BLE001
        default_in = default_out = -1
    out = []
    seen = set()
    for i, d in enumerate(all_devs):
        if api is not None and d["hostapi"] != api:
            continue
        ch = d["max_input_channels"] if kind == "input" else d["max_output_channels"]
        if ch <= 0:
            continue
        name = d["name"]
        if name in seen:
            continue
        seen.add(name)
        is_def = i == (default_in if kind == "input" else default_out)
        out.append(AudioDevice(id=_stable_id(kind, name), name=name, kind=kind, index=i,
                               hostapi=sd.query_hostapis(d["hostapi"])["name"], channels=int(ch),
                               samplerate=float(d["default_samplerate"]), is_default=is_def,
                               is_virtual=_is_virtual(name, kind)))
    if api is not None and not any(x.is_default for x in out):
        # WASAPI default device index differs from the global default; match by name
        try:
            dname = sd.query_devices(kind=kind)["name"]
            for x in out:
                if dname and (x.name.startswith(dname[:20]) or dname.startswith(x.name[:20])):
                    x.is_default = True
                    break
        except Exception:  # noqa: BLE001
            pass
    return out


def physical_devices(kind: str) -> list[AudioDevice]:
    return [d for d in list_devices(kind) if not d.is_virtual]


def find(kind: str, device_id: Optional[str]) -> Optional[AudioDevice]:
    if not device_id:
        return None
    for d in list_devices(kind):
        if d.id == device_id or d.name == device_id or d.pulse_name == device_id:
            return d
    return None


def default_device(kind: str, physical: bool = True) -> Optional[AudioDevice]:
    devs = physical_devices(kind) if physical else list_devices(kind)
    for d in devs:
        if d.is_default:
            return d
    return devs[0] if devs else None


# --------------------------------------------------- virtual device routing
def ensure_linux_virtual_devices() -> bool:
    """Create PulseAudio/PipeWire null sinks for the virtual mic and speaker."""
    exe = _pactl()
    if not exe:
        return False
    sinks = {s.get("name") for s in _pactl_json("sinks")}
    sources = {s.get("name") for s in _pactl_json("sources")}
    cmds = []
    if LINUX_MIC_SINK not in sinks:
        cmds.append([exe, "load-module", "module-null-sink", f"sink_name={LINUX_MIC_SINK}",
                     f"sink_properties=device.description={APP_NAME}-Mic-Feed"])
    if LINUX_MIC_SOURCE not in sources:
        cmds.append([exe, "load-module", "module-remap-source", f"master={LINUX_MIC_SINK}.monitor",
                     f"source_name={LINUX_MIC_SOURCE}",
                     f"source_properties=device.description=Microphone-({APP_NAME})"])
    if LINUX_SPEAKER_SINK not in sinks:
        cmds.append([exe, "load-module", "module-null-sink", f"sink_name={LINUX_SPEAKER_SINK}",
                     f"sink_properties=device.description=Speakers-({APP_NAME})"])
    ok = True
    for c in cmds:
        try:
            r = subprocess.run(c, capture_output=True, text=True, timeout=5)
            ok &= r.returncode == 0
        except Exception as e:  # noqa: BLE001
            log.warning("pactl failed: %s", e)
            ok = False
    return ok


def virtual_mic_output(preferred: str = "") -> Optional[AudioDevice]:
    """Playback device the processed microphone is written to."""
    outs = list_devices("output")
    if preferred:
        for d in outs:
            if preferred in (d.id, d.name, d.pulse_name):
                return d
    for d in outs:
        if d.pulse_name == LINUX_MIC_SINK:
            return d
    order = ["cable input", "cable-a input", "voicemeeter input", "hi-fi cable input", "virtual audio",
             "blackhole", "vb-audio"]
    for hint in order:
        for d in outs:
            if hint in d.name.lower() and "cable-b" not in d.name.lower():
                return d
    return None


def virtual_speaker_input(preferred: str = "", mic_out: Optional[AudioDevice] = None) -> Optional[AudioDevice]:
    """Capture device that receives what apps play to the virtual speaker."""
    ins = list_devices("input")
    if preferred:
        for d in ins:
            if preferred in (d.id, d.name, d.pulse_name):
                return d
    for d in ins:
        if d.pulse_name == f"{LINUX_SPEAKER_SINK}.monitor":
            return d
    pair_name = ""
    if mic_out is not None:
        pair_name = mic_out.name.lower().replace("input", "output")
    order = ["cable-b output", "voicemeeter aux output", "hi-fi cable output", "cable output", "blackhole"]
    for hint in order:
        for d in ins:
            n = d.name.lower()
            if hint in n and (not pair_name or not n.startswith(pair_name[:12])):
                return d
    return None


def loopback_partner(dev: AudioDevice) -> str:
    """Return a name fragment for the other end of a virtual cable."""
    n = dev.name.lower()
    if "input" in n:
        return n.replace("input", "output")[:14]
    if "output" in n:
        return n.replace("output", "input")[:14]
    return n[:14]


def would_self_loop(mic_in: Optional[AudioDevice], virtual_out: Optional[AudioDevice]) -> bool:
    if mic_in is None or virtual_out is None:
        return False
    if mic_in.pulse_name and mic_in.pulse_name in (f"{LINUX_MIC_SINK}.monitor", LINUX_MIC_SOURCE):
        return True
    return mic_in.is_virtual and mic_in.name.lower().startswith(loopback_partner(virtual_out))


def setup_instructions() -> str:
    from ..i18n import tr
    if sys.platform == "win32":
        return tr("Install VB-Audio Virtual Cable (free) for the virtual microphone. For speaker effects install "
                  "a second cable (VB-Audio Cable A+B, Hi-Fi Cable or VoiceMeeter). In your chat/stream app select "
                  "'CABLE Output' as the microphone. {app} writes the processed microphone into 'CABLE Input'.",
                  app=APP_NAME)
    if sys.platform.startswith("linux"):
        return tr("{app} creates 'Microphone ({app})' and 'Speakers ({app})' through PipeWire/PulseAudio "
                  "automatically (pactl).", app=APP_NAME)
    return tr("Install BlackHole (2ch) to get a virtual microphone.")
