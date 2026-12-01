"""Audio effect processors (mic + speaker) operating on 10 ms / 480-sample hops."""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from ..core import catalog, models
from ..core.inference import audio_session_factory
from ..core.log import get_logger
from . import dsp
from .dfn import DeepFilterNet3, DfnModelPaths, strength_to_atten_db

log = get_logger("audio.effects")

HOP = 480
SR = 48000


def dfn_paths(allow_download: bool = True) -> Optional[DfnModelPaths]:
    enc = models.ensure("dfn3_enc", allow_download=allow_download)
    erb = models.ensure("dfn3_erb_dec", allow_download=allow_download)
    df = models.ensure("dfn3_df_dec", allow_download=allow_download)
    if enc and erb and df:
        return DfnModelPaths(str(enc), str(erb), str(df))
    return None


class AudioEffect:
    effect_id = ""
    latency = 0

    def configure(self, params: dict) -> None:  # pragma: no cover - interface
        pass

    def process(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        return x

    def reset(self) -> None:
        pass


class _HopSplit:
    def __init__(self, inner, inner_hop: int):
        self.inner = inner
        self.inner_hop = inner_hop

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.inner_hop == len(x):
            return self.inner.process_hop(x)
        return np.concatenate([self.inner.process_hop(x[i:i + self.inner_hop])
                               for i in range(0, len(x), self.inner_hop)])


class NoiseRemoval(AudioEffect):
    """DeepFilterNet3 (neural) with a model-free spectral fallback."""

    def __init__(self, effect_id: str = "noise_removal", allow_download: bool = True):
        self.effect_id = effect_id
        self.backend = "spectral"
        self._dfn: Optional[DeepFilterNet3] = None
        self._fallback = dsp.SpectralDenoiser()
        paths = dfn_paths(allow_download)
        if paths:
            try:
                self._dfn = DeepFilterNet3(paths, audio_session_factory)
                self.backend = "deepfilternet3"
            except Exception as e:  # noqa: BLE001
                log.warning("DeepFilterNet3 unavailable (%s); using spectral denoiser", e)
        self.latency = DeepFilterNet3.latency_samples if self._dfn else self._fallback.latency
        self.strength = 1.0

    def configure(self, params: dict) -> None:
        self.strength = float(params.get("strength", self.strength))
        if self._dfn:
            self._dfn.set_atten_lim(strength_to_atten_db(self.strength))
        self._fallback.set_strength(self.strength)

    @property
    def lsnr(self) -> float:
        return self._dfn.last_lsnr if self._dfn else 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if self._dfn:
            return self._dfn.process_hop(x)
        return self._fallback.process_hop(x)

    def reset(self) -> None:
        if self._dfn:
            self._dfn.reset()
        self._fallback.reset()


class RoomEchoRemoval(AudioEffect):
    """Neural room-echo removal (our GRU model, see training/dereverb) with the
    classic chain as fallback: online WPE followed by statistical late-reverb
    suppression with blind RT60 tracking."""

    def __init__(self, effect_id: str = "room_echo_removal"):
        from . import neural_dereverb
        self.effect_id = effect_id
        self.backend = "dsp"
        self._nn = None
        if neural_dereverb.available():
            try:
                self._nn = neural_dereverb.NeuralDereverb(audio_session_factory)
                self.backend = "neural"
            except Exception as e:  # noqa: BLE001
                log.warning("neural room echo removal unavailable (%s); using DSP", e)
        self._wpe = dsp.OnlineWPE()
        self._d = dsp.DereverbSuppressor()
        self._run = _HopSplit(self._d, self._d.hop)
        self.latency = self._nn.latency if self._nn else self._wpe.latency + self._d.latency

    def configure(self, params: dict) -> None:
        s = float(params.get("strength", 0.8))
        self._d.set_strength(s)
        self._wpe.amount = min(1.0, 0.4 + s)
        if self._nn:
            self._nn.set_strength(s)

    def process(self, x: np.ndarray) -> np.ndarray:
        if self._nn:
            return self._nn.process_hop(x)
        return self._run(self._wpe.process_hop(x))

    @property
    def rt60(self) -> float:
        return self._d.rt60

    def reset(self) -> None:
        if self._nn:
            self._nn.reset()
        self._wpe.reset()
        self._d.reset()


# Studio voice EQ voicings: (filter kind, freq, Q, gain dB)
STUDIO_PROFILES: dict[str, dict] = {
    "default": {"eq": [("highpass", 75, 0.707), ("lowshelf", 120, 0.7, 1.5), ("peak", 300, 1.0, -2.0),
                       ("peak", 3500, 0.9, 2.5), ("highshelf", 10000, 0.7, 2.0)],
                "comp": dict(threshold_db=-22, ratio=3.0, makeup_db=5.0), "air": 0.05, "target_db": -18},
    "bright": {"eq": [("highpass", 90, 0.707), ("peak", 250, 1.0, -2.5), ("peak", 4500, 0.8, 4.0),
                      ("highshelf", 9000, 0.7, 4.5)],
               "comp": dict(threshold_db=-22, ratio=3.0, makeup_db=5.0), "air": 0.10, "target_db": -18},
    "full": {"eq": [("highpass", 60, 0.707), ("lowshelf", 110, 0.7, 4.0), ("peak", 220, 1.2, 1.0),
                    ("peak", 450, 1.0, -2.5), ("peak", 3000, 0.9, 2.0), ("highshelf", 11000, 0.7, 1.5)],
             "comp": dict(threshold_db=-24, ratio=3.5, makeup_db=6.0), "air": 0.04, "target_db": -17},
    "warm": {"eq": [("highpass", 65, 0.707), ("lowshelf", 150, 0.7, 2.5), ("peak", 250, 1.0, 1.5),
                    ("peak", 2800, 1.0, 0.5), ("highshelf", 7500, 0.7, -3.0)],
             "comp": dict(threshold_db=-22, ratio=2.5, makeup_db=5.0), "air": 0.0, "target_db": -18},
}


class StudioVoice(AudioEffect):
    """Enhancement chain: neural denoise -> dereverb -> voicing EQ -> de-ess ->
    leveller/compressor -> air -> limiter. Mic profiles change the voicing."""

    effect_id = "studio_voice"

    def __init__(self, allow_download: bool = True):
        self._nr = NoiseRemoval("studio_voice", allow_download)
        self._nr.configure({"strength": 1.0})
        self._dr = RoomEchoRemoval("studio_voice")
        self._dr.configure({"strength": 0.7})
        self._agc_gain = 1.0
        self.profile = ""
        self.latency = self._nr.latency + self._dr.latency
        self._build("default")

    def _build(self, profile: str) -> None:
        p = STUDIO_PROFILES.get(profile, STUDIO_PROFILES["default"])
        self.profile = profile
        self._eq = dsp.FilterChain(p["eq"])
        self._deess = dsp.DeEsser()
        self._gate = dsp.Gate(threshold_db=-58)
        self._comp = dsp.Compressor(**p["comp"])
        self._air = dsp.Exciter(amount=p["air"])
        self._lim = dsp.Limiter(-1.0)
        self._target = p["target_db"]

    def configure(self, params: dict) -> None:
        prof = str(params.get("micProfile", "default")).lower()
        if prof != self.profile:
            self._build(prof)

    def process(self, x: np.ndarray) -> np.ndarray:
        y = self._nr.process(x)
        y = self._dr.process(y)
        y = self._gate(y)
        # slow leveller toward the profile target before the compressor
        lvl = dsp.rms_db(y)
        if lvl > -50:
            desired = 10 ** ((self._target - lvl) / 20)
            desired = min(max(desired, 0.25), 8.0)
            self._agc_gain = 0.995 * self._agc_gain + 0.005 * desired
        y = y * self._agc_gain
        y = self._eq(y)
        y = self._deess(y)
        y = self._comp(y)
        y = self._air(y)
        return self._lim(y)

    def reset(self) -> None:
        self._nr.reset()
        self._dr.reset()
        self._build(self.profile or "default")


def create_effect(effect_id: str, allow_download: bool = True, engine: str = "openbroadcast",
                  nvidia_dir: Optional[str] = None) -> AudioEffect:
    """`engine` "nvidia" uses NVIDIA's original model (openbroadcast/nvidia) when the runtime is
    configured and has one for this effect; otherwise, and on any failure, OpenBroadcast's own.
    The returned effect's `backend` names the engine that actually runs."""
    reason = None
    if engine == "nvidia":
        from ..nvidia import afx_runtime_dir
        from ..nvidia.afx import EFFECTS as NV_EFFECTS
        runtime = afx_runtime_dir(nvidia_dir)
        if effect_id not in NV_EFFECTS:
            reason = "NVIDIA publishes no model for this effect"
        elif runtime is None:
            reason = "no NVIDIA Audio Effects folder is set (Settings > AI processing)"
        else:
            try:
                from ..nvidia.afx import MaxineAudioEffect
                return MaxineAudioEffect(effect_id, runtime)
            except Exception as e:  # noqa: BLE001
                reason = f"{type(e).__name__}: {e}"
        log.warning("%s: NVIDIA engine not used (%s); using OpenBroadcast's", effect_id, reason)
    eff = _open_effect(effect_id, allow_download)
    eff.nvidia_fallback = reason
    return eff


def _open_effect(effect_id: str, allow_download: bool) -> AudioEffect:
    if effect_id in ("noise_removal", "speaker_noise_removal"):
        return NoiseRemoval(effect_id, allow_download)
    if effect_id in ("room_echo_removal", "speaker_echo_removal"):
        return RoomEchoRemoval(effect_id)
    if effect_id == "studio_voice":
        return StudioVoice(allow_download)
    raise KeyError(effect_id)


class AudioChain:
    """Ordered, hot-reconfigurable chain of audio effects for one section."""

    def __init__(self, section: str, allow_download: bool = True, engine: str = "openbroadcast",
                 nvidia_dir: Optional[str] = None):
        self.section = section
        self.engine = engine
        self.nvidia_dir = nvidia_dir
        self.order = catalog.MIC_PIPELINE_ORDER if section == catalog.MICROPHONE else catalog.SPEAKER_PIPELINE_ORDER
        self.allow_download = allow_download
        self._effects: dict[str, AudioEffect] = {}
        self._active: list[AudioEffect] = []
        self._lock = threading.Lock()
        self.bypass = False

    def update(self, enabled: dict[str, dict]) -> None:
        """``enabled`` maps effect id -> params for the effects that are on."""
        active = []
        for eid in self.order:
            if eid not in enabled:
                continue
            eff = self._effects.get(eid)
            if eff is None:
                eff = create_effect(eid, self.allow_download, enabled[eid].get("engine", self.engine),
                                    self.nvidia_dir)
                self._effects[eid] = eff
            eff.configure(enabled[eid])
            active.append(eff)
        with self._lock:
            newly = [e for e in active if e not in self._active]
            for e in newly:
                e.reset()
            self._active = active

    def reload(self, engine: Optional[str] = None, nvidia_dir: Optional[str] = None) -> None:
        """Drop cached effect instances (e.g. after models were downloaded or the engine changed)."""
        with self._lock:
            if engine is not None:
                self.engine = engine
            if nvidia_dir is not None:
                self.nvidia_dir = nvidia_dir
            for e in self._effects.values():
                close = getattr(e, "close", None)
                if close:
                    close()
            self._effects = {}
            self._active = []

    @property
    def active_ids(self) -> list[str]:
        return [e.effect_id for e in self._active]

    @property
    def latency(self) -> int:
        return sum(e.latency for e in self._active)

    def backend_info(self) -> dict:
        """{effect id: engine info (openbroadcast.core.engines)} for every effect built so far."""
        from ..core import engines
        names = {"deepfilternet3": "DeepFilterNet3", "spectral": "spectral denoiser",
                 "neural": "neural echo removal", "dsp": "DSP echo removal"}
        info = {}
        for eid, e in self._effects.items():
            if getattr(e, "backend", "") == engines.NVIDIA:
                info[eid] = engines.info(engines.NVIDIA, getattr(e, "model_name", ""))
                continue
            if hasattr(e, "_nr") and hasattr(e, "_dr"):   # studio voice: its two stages
                detail = (f"{names.get(e._nr.backend, e._nr.backend)} + "
                          f"{names.get(e._dr.backend, e._dr.backend)} + voice shaping")
            else:
                b = getattr(e, "backend", "dsp")
                detail = names.get(b, b)
            info[eid] = engines.info(engines.OPEN, detail, getattr(e, "nvidia_fallback", None))
        return info

    def process(self, x: np.ndarray) -> np.ndarray:
        with self._lock:
            chain = list(self._active)
        if self.bypass or not chain:
            return x
        y = x
        for e in chain:
            try:
                y = e.process(y)
            except Exception as err:  # noqa: BLE001
                if getattr(e, "backend", "") != "nvidia-maxine":
                    raise
                y = self._replace_failed(e, err).process(y)
        return y

    def _replace_failed(self, failed, err: Exception) -> AudioEffect:
        """NVIDIA's runtime failed mid-stream: OpenBroadcast's model takes over the effect, and
        reports why, rather than the route going silent or the failure being hidden."""
        reason = f"NVIDIA call failed: {type(err).__name__}: {err}"
        log.warning("%s: %s; switching to OpenBroadcast's", failed.effect_id, reason)
        eff = _open_effect(failed.effect_id, self.allow_download)
        eff.nvidia_fallback = reason
        eff.configure(getattr(failed, "params", None) or {})
        eff.reset()
        with self._lock:
            self._effects[failed.effect_id] = eff
            self._active = [eff if a is failed else a for a in self._active]
        try:
            failed.close()
        except Exception:  # noqa: BLE001
            pass
        return eff


def process_offline(audio: np.ndarray, enabled: dict[str, dict], section: str = catalog.MICROPHONE,
                    progress=None) -> np.ndarray:
    """Process a whole mono 48 kHz signal; output is latency-compensated."""
    chain = AudioChain(section)
    chain.update(enabled)
    lat = chain.latency
    n = len(audio)
    pad = (-(n + lat)) % HOP
    x = np.concatenate([audio.astype(np.float32), np.zeros(lat + pad, np.float32)])
    out = np.empty_like(x)
    nb = len(x) // HOP
    for i in range(nb):
        out[i * HOP:(i + 1) * HOP] = chain.process(x[i * HOP:(i + 1) * HOP])
        if progress and i % 200 == 0:
            progress(i / nb)
    return out[lat:lat + n]
