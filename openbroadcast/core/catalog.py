"""Effect catalog: the single source of truth for UI, pipelines and the MCP gateway.

Public effect ids and parameter names follow the NVIDIA Broadcast 2.3 agent
contract so existing automations/agents work unchanged. Extra parameters that
this app adds (e.g. ``naturalGaze``) are optional and documented as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

CAMERA = "camera"
MICROPHONE = "microphone"
SPEAKER = "speaker"
SECTIONS = (CAMERA, MICROPHONE, SPEAKER)

STUDIO_VOICE_PROFILES = ["default", "bright", "full", "warm"]
STUDIO_VOICE_PROFILE_LABELS = {
    "default": ("Default", "Natural, balanced and faithful sound"),
    "bright": ("Bright", "Crisp, clear and present"),
    "full": ("Full", "Rich low end and broadcast body"),
    "warm": ("Warm", "Smooth, soft and intimate"),
}
QUALITY_MODES = ["performance", "quality"]
FRAMEGEN_MODELS = ["performance", "balanced", "quality"]
BACKGROUND_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".mp4", ".mov", ".mkv", ".avi", ".webm")
VIDEO_BACKGROUND_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm")


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: str  # number | enum | boolean | string | integer
    default: Any
    description: str
    min: Optional[float] = None
    max: Optional[float] = None
    enum: Optional[list] = None
    label: str = ""
    extension: bool = False  # not part of the upstream contract
    ui: bool = True
    #: for a number that NVIDIA's model takes only certain values of: ((value, label), ...). The
    #: interface offers those, by name, in place of a slider.
    levels: Optional[tuple] = None

    def coerce(self, value: Any) -> Any:
        if self.type == "number":
            v = float(value)
            if self.min is not None:
                v = max(self.min, v)
            if self.max is not None:
                v = min(self.max, v)
            return v
        if self.type == "integer":
            v = int(value)
            if self.enum is not None and v not in self.enum:
                raise ValueError(f"{self.name} must be one of {self.enum}")
            if self.min is not None:
                v = max(int(self.min), v)
            if self.max is not None:
                v = min(int(self.max), v)
            return v
        if self.type == "enum":
            v = str(value).lower()
            if v not in [str(e).lower() for e in self.enum or []]:
                raise ValueError(f"{self.name} must be one of {self.enum}")
            return v
        if self.type == "boolean":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if self.type == "string":
            return "" if value is None else str(value)
        return value

    def schema(self) -> dict:
        t = {"number": "number", "integer": "integer", "enum": "string", "boolean": "boolean",
             "string": "string"}[self.type]
        s: dict = {"type": t, "description": self.description}
        if self.min is not None:
            s["minimum"] = self.min
        if self.max is not None:
            s["maximum"] = self.max
        if self.enum is not None:
            s["enum"] = list(self.enum)
        return s


@dataclass(frozen=True)
class EffectSpec:
    id: str
    section: str
    label: str
    description: str
    params: tuple = ()
    guidance: str = ""
    badges: tuple = ()
    media: str = "video"  # video | audio
    file_supported: bool = True
    group: str = ""  # UI grouping (e.g. virtual background)
    default_enabled: bool = False
    order: int = 0
    extra: dict = field(default_factory=dict)

    def param(self, name: str) -> Optional[ParamSpec]:
        for p in self.params:
            if p.name == name:
                return p
        return None

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def describe(self, accessible: bool = True) -> dict:
        d = {"id": self.id, "label": self.label, "section": self.section,
             "description": self.description, "accessible": accessible}
        if self.params:
            d["params"] = []
            for p in self.params:
                entry = {"name": p.name, "type": p.type, "description": p.description}
                if p.min is not None:
                    entry["min"] = p.min
                if p.max is not None:
                    entry["max"] = p.max
                if p.enum is not None:
                    entry["enum"] = list(p.enum)
                if p.extension:
                    entry["extension"] = True
                if p.levels:
                    entry["levels"] = [{"value": v, "label": name} for v, name in p.levels]
                d["params"].append(entry)
        if self.guidance:
            d["guidance"] = self.guidance
        if self.badges:
            d["badges"] = list(self.badges)
        return d


def _strength(default: float, desc: str = "Effect strength, 0-1.") -> ParamSpec:
    return ParamSpec("strength", "number", default, desc, 0.0, 1.0, label="Strength")


def _mode(default: str = "quality", extension: bool = False) -> ParamSpec:
    return ParamSpec("mode", "enum", default, "Quality vs performance.", enum=QUALITY_MODES,
                     label="Mode", extension=extension)


#: Defaults are NVIDIA's own where NVIDIA states one: Denoising strength 0, BackgroundBlur strength
#: 0.5 and GreenScreen's quality mode (Video Effects SDK programming guide), and intensity_ratio 1.0
#: for the audio effects (the configuration of the Audio Effects SDK's samples). Settings that are
#: OpenBroadcast's own (auto frame's zoom, the key light, the vignette) have no such source.
EFFECTS: list[EffectSpec] = [
    # ---------------------------------------------------------------- camera
    EffectSpec("background_blur", CAMERA, "Blur", "Blurs your background from soft bokeh to full blur",
               (_strength(0.5), _mode("quality")), group="virtual_background", order=10),
    EffectSpec("background_replace", CAMERA, "Replace", "Customize and personalize your webcam background",
               (ParamSpec("imagePath", "string", "", "Absolute path to a background image or video.",
                          label="Background"),
                _mode("quality", extension=True)), group="virtual_background", order=11),
    EffectSpec("background_remove", CAMERA, "Remove",
               "Removes your background and replaces it with a transparent frame",
               (_mode("quality", extension=True),
                ParamSpec("fillColor", "string", "#000000",
                          "Colour shown where the background was removed for apps without alpha (hex).",
                          label="Fill colour", extension=True)),
               group="virtual_background", order=12),
    EffectSpec("virtual_key_light", CAMERA, "Virtual key light",
               "Relights you as if you had a virtual key light",
               (ParamSpec("warmth", "number", 0.5, "Light colour, 0 = cool to 1 = warm.", 0.0, 1.0, label="Warmth"),
                ParamSpec("strength", "number", 0.7, "Light intensity, 0-1.", 0.0, 1.0, label="Intensity",
                          extension=True),
                ParamSpec("environmentPath", "string", "",
                          "Optional custom environment (HDRI .hdr/.exr or image) to light you with.",
                          label="Custom environment", extension=True)),
               badges=("beta",), order=20),
    EffectSpec("vignette", CAMERA, "Vignette", "Darkens the corners of the frame",
               (_strength(0.5), ParamSpec("faceTracking", "boolean", True, "Centre the vignette on your face.",
                                          label="Face tracking")), order=30),
    EffectSpec("video_noise_removal", CAMERA, "Video noise removal",
               "Reduces video noise typically found in low light situations",
               # NVIDIA's Denoising has two strengths and no others: 0, "a weak effect, which places a
               # higher emphasis on texture preservation", its default, and 1, "a strong effect, which
               # places a higher emphasis on noise removal" (Video Effects SDK programming guide)
               (ParamSpec("strength", "number", 0.0,
                          "Denoise strength: 0 (low) keeps more detail, 1 (high) removes more noise. NVIDIA's "
                          "model has these two; a value in between takes the nearer.", 0.0, 1.0, label="Strength",
                          extension=True, levels=((0.0, "Low"), (1.0, "High"))),
                # Live, NVIDIA's model does not keep up with a camera at the frame's own size on every
                # GPU (89 ms a 1080p frame on an RX 9070 XT): it is then given a smaller picture and
                # the result is resized. How small shows, so it is the user's choice.
                ParamSpec("detail", "enum", "balanced",
                          "The picture NVIDIA's model is given when it cannot keep up with the camera at "
                          "the frame's own size: full (always the frame's own size, however slow), balanced "
                          "(never under 720 lines) or fast (down to 540 lines).",
                          enum=["full", "balanced", "fast"], label="Detail", extension=True)), order=5),
    EffectSpec("video_super_resolution", CAMERA, "Video super resolution", "Increases resolution of the video",
               (ParamSpec("outputWidth", "integer", 0, "Output width in pixels (0 = derive from height).", 0, 4096,
                          label="Output width"),
                ParamSpec("outputHeight", "integer", 1440, "Output height in pixels.", 0, 4096,
                          label="Output height"),
                _mode("quality")), badges=("high GPU usage",), order=40),
    EffectSpec("video_frame_generation", CAMERA, "Video frame generation", "Increases frame rate of the video",
               (ParamSpec("multiplier", "integer", 2, "Frame rate multiplier.", enum=[2, 4], label="Multiplier"),
                ParamSpec("model", "enum", "balanced", "Interpolation model.", enum=FRAMEGEN_MODELS, label="Model")),
               badges=("high GPU usage",), order=50),
    EffectSpec("eye_contact", CAMERA, "Eye contact", "Redirects your gaze toward the camera",
               (ParamSpec("naturalGaze", "boolean", True, "Retains some eye movement for a natural looking feel",
                          label="Natural gaze", extension=True),
                ParamSpec("strength", "number", 1.0, "Correction strength, 0-1.", 0.0, 1.0, label="Strength",
                          extension=True)),
               badges=("beta",), order=3),
    EffectSpec("auto_frame", CAMERA, "Auto frame", "Keeps camera zoomed and centered on you while you move",
               (ParamSpec("zoom", "number", 0.5, "Zoom level, 0-1.", 0.0, 1.0, label="Zoom"),), order=2),
    # ------------------------------------------------------------ microphone
    EffectSpec("noise_removal", MICROPHONE, "Noise removal", "Reduces background noise", (_strength(1.0),),
               media="audio", order=1),
    EffectSpec("room_echo_removal", MICROPHONE, "Room echo removal", "Reduces reverb sound", (_strength(1.0),),
               media="audio", order=2),
    EffectSpec("studio_voice", MICROPHONE, "Studio voice",
               "Enhances quality to simulate a high-end recording studio",
               (ParamSpec("micProfile", "enum", "default", "Studio Voice mic profile.", enum=STUDIO_VOICE_PROFILES,
                          label="Mic profile"),),
               guidance="Not recommended to use with games or GPU intensive apps.", badges=("high GPU usage",),
               media="audio", order=3),
    # --------------------------------------------------------------- speaker
    EffectSpec("speaker_noise_removal", SPEAKER, "Noise removal",
               "Reduces background noise on audio played on speakers", (_strength(1.0),), media="audio",
               file_supported=False, order=1),
    EffectSpec("speaker_echo_removal", SPEAKER, "Room echo removal",
               "Reduces reverb sound on audio played on speakers", (_strength(1.0),), media="audio",
               file_supported=False, order=2),
]

BY_ID: dict[str, EffectSpec] = {e.id: e for e in EFFECTS}

INCOMPATIBLE_GROUPS: list[list[str]] = [
    ["background_blur", "background_replace", "background_remove"],
    ["noise_removal", "studio_voice"],
    ["room_echo_removal", "studio_voice"],
]

GROUP_LABELS = {"virtual_background": ("Virtual background", "Blur, remove, or replace your background")}

# Order in which camera effects are applied in the pipeline
CAMERA_PIPELINE_ORDER = ["video_noise_removal", "auto_frame", "eye_contact", "virtual_key_light",
                         "background_blur", "background_replace", "background_remove", "vignette",
                         "video_super_resolution", "video_frame_generation"]
MIC_PIPELINE_ORDER = ["noise_removal", "room_echo_removal", "studio_voice"]
SPEAKER_PIPELINE_ORDER = ["speaker_noise_removal", "speaker_echo_removal"]


def effects_for(section: str) -> list[EffectSpec]:
    return sorted([e for e in EFFECTS if e.section == section], key=lambda e: e.order)


def conflicts_of(effect_id: str) -> list[str]:
    out: list[str] = []
    for g in INCOMPATIBLE_GROUPS:
        if effect_id in g:
            out.extend(x for x in g if x != effect_id and x not in out)
    return out


def validate_params(effect_id: str, params: Optional[dict]) -> dict:
    """Coerce and validate params; unknown names raise ValueError."""
    spec = BY_ID[effect_id]
    out = {}
    for k, v in (params or {}).items():
        p = spec.param(k)
        if p is None:
            raise ValueError(f"Unknown parameter '{k}' for {effect_id}")
        out[k] = p.coerce(v)
    return out
