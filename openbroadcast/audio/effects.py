"""Audio effect processors (mic + speaker) operating on 10 ms / 480-sample hops."""
from __future__ import annotations

import threading
import time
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
        s = float(params.get("strength", 1.0))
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


class UnavailableEffect:
    """NVIDIA only mode: an effect whose NVIDIA model cannot run. No open model takes its place:
    it does not process (the audio passes through unchanged) and reports why."""

    latency = 0

    def __init__(self, effect_id: str, reason: str):
        from ..core import engines
        self.backend = engines.FAILED
        self.effect_id = effect_id
        self.reason = reason
        self.params: dict = {}

    def configure(self, params: dict) -> None:
        self.params = dict(params)

    def process(self, x: np.ndarray) -> np.ndarray:
        return x

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


#: why an NVIDIA effect's block went through a stand-in
BUSY_REASON = "NVIDIA's runtime is loading a model"


class LoadingReason(str):
    """Why NVIDIA's effect is not running yet: its model is being loaded. The chain is rebuilt
    when it is in (the NVIDIA service's on_change)."""


def _nvidia_effect(effect_id: str, nvidia_dir: Optional[str]):
    """(NVIDIA's effect, None) or (None, why it cannot run; a LoadingReason while its model loads)."""
    from ..core import engines
    from ..nvidia import afx_runtime_dir, audio_factory
    from ..nvidia.afx import EFFECTS as NV_EFFECTS
    if effect_id not in NV_EFFECTS:
        return None, "NVIDIA publishes no model for this effect"
    factory = audio_factory()
    if factory is not None:                     # the NVIDIA worker process (openbroadcast/nvidia/worker)
        try:
            return factory(effect_id), None
        except engines.NotReady as e:
            return None, LoadingReason(str(e))
        except Exception as e:  # noqa: BLE001
            return None, f"{type(e).__name__}: {e}"
    from ..nvidia import in_process_refused
    why = in_process_refused("Audio Effects")
    if why:
        return None, why
    runtime = afx_runtime_dir(nvidia_dir)
    if runtime is None:
        from ..nvidia import runtime_problem
        return None, runtime_problem(nvidia_dir, "Audio Effects")
    try:
        from ..nvidia.afx import MaxineAudioEffect
        return MaxineAudioEffect(effect_id, runtime), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def create_effect(effect_id: str, allow_download: bool = True, engine: str = "openbroadcast",
                  nvidia_dir: Optional[str] = None, strict: bool = False, loading: Optional[str] = None):
    """`engine` "nvidia" uses NVIDIA's original model (openbroadcast/nvidia) when it can run.
    Otherwise OpenBroadcast's own runs and says why (NVIDIA preferred), or, with `strict` (NVIDIA
    only), nothing runs and an UnavailableEffect says why. The returned effect's `backend` names the
    engine that actually runs. `loading`: NVIDIA's model for this effect is already known to be
    loading (the combined model of a pair), so NVIDIA's engine is not asked for it again."""
    reason = LoadingReason(loading) if loading else None
    if engine == "nvidia":
        if reason is None:
            eff, reason = _nvidia_effect(effect_id, nvidia_dir)
            if eff is not None:
                return eff
        say = log.info if isinstance(reason, LoadingReason) else log.warning
        if strict:
            say("%s: NVIDIA engine cannot run (%s); NVIDIA only mode, so not processing", effect_id, reason)
            return UnavailableEffect(effect_id, reason)
        say("%s: NVIDIA engine not used (%s); using OpenBroadcast's", effect_id, reason)
    eff = _open_effect(effect_id, allow_download)
    eff.nvidia_fallback = reason
    return eff


#: effects NVIDIA's combined dereverb+denoiser model performs in one pass, per section
COMBINED = {catalog.MICROPHONE: ("noise_removal", "room_echo_removal"),
            catalog.SPEAKER: ("speaker_noise_removal", "speaker_echo_removal")}
COMBINED_MODEL = "noise_and_echo_removal"


def _open_effect(effect_id: str, allow_download: bool) -> AudioEffect:
    if effect_id in ("noise_removal", "speaker_noise_removal"):
        return NoiseRemoval(effect_id, allow_download)
    if effect_id in ("room_echo_removal", "speaker_echo_removal"):
        return RoomEchoRemoval(effect_id)
    if effect_id == "studio_voice":
        return StudioVoice(allow_download)
    raise KeyError(effect_id)


class AudioChain:
    """Ordered, hot-reconfigurable chain of audio effects for one section.

    With NVIDIA's engine, noise removal and echo removal enabled together run as NVIDIA's combined
    dereverb+denoiser model (one pass, as NVIDIA Broadcast does), reported for both effects."""

    def __init__(self, section: str, allow_download: bool = True, engine: str = "openbroadcast",
                 nvidia_dir: Optional[str] = None, strict: bool = False):
        self.section = section
        self.engine = engine
        self.nvidia_dir = nvidia_dir
        self.strict = strict
        self.order = catalog.MIC_PIPELINE_ORDER if section == catalog.MICROPHONE else catalog.SPEAKER_PIPELINE_ORDER
        self.allow_download = allow_download
        self._effects: dict = {}
        self._active: list = []
        self._lock = threading.Lock()
        self.bypass = False
        #: why nothing is processed for now ("" when it is): the hardware test has the GPU to itself
        self.paused = ""
        #: what processes a block in an NVIDIA effect's place while NVIDIA's runtime is loading a
        #: model for another effect and does not answer in time: by effect object, with when
        self._standins: dict = {}

    def _combined(self, pair: tuple) -> Optional[object]:
        """NVIDIA's combined model for `pair`, built once; None if it cannot run (the two effects
        then run separately, each reporting its own engine)."""
        cur = self._effects.get(pair[0])
        if getattr(cur, "covers", None) == pair:
            return cur
        eff, why = _nvidia_effect(COMBINED_MODEL, self.nvidia_dir)
        self._combined_loading = str(why) if isinstance(why, LoadingReason) else None
        if eff is None:
            if not self._combined_loading:
                log.info("combined noise and echo model unavailable (%s); running them separately", why)
            return None
        eff.covers = pair
        for eid in pair:
            old = self._effects.get(eid)
            if old is not None and old is not eff:
                getattr(old, "close", lambda: None)()
            self._effects[eid] = eff
        return eff

    def update(self, enabled: dict[str, dict]) -> None:
        """``enabled`` maps effect id -> params for the effects that are on."""
        active = []
        pair = COMBINED.get(self.section)
        use_pair = (pair is not None and self.engine == "nvidia" and all(e in enabled for e in pair))
        self._combined_loading = None
        combined = self._combined(pair) if use_pair else None
        # while the combined model loads, its two effects wait for it: NVIDIA's single models are
        # not loaded as well, only to be dropped when the combined one is in
        waiting = self._combined_loading if use_pair and combined is None else None
        for eid in self.order:
            if eid not in enabled:
                continue
            if combined is not None and eid in pair:
                if eid == pair[0]:
                    combined.configure(enabled[eid])
                    active.append(combined)
                continue
            eff = self._effects.get(eid)
            if eff is not None and getattr(eff, "covers", None):
                # was part of the combined model, which no longer applies
                if not any(e is eff for k, e in self._effects.items() if k != eid and k in enabled):
                    getattr(eff, "close", lambda: None)()
                eff = None
            if eff is None:
                eff = create_effect(eid, self.allow_download, enabled[eid].get("engine", self.engine),
                                    self.nvidia_dir, self.strict,
                                    loading=waiting if waiting and eid in pair else None)
                self._effects[eid] = eff
            eff.configure(enabled[eid])
            active.append(eff)
        with self._lock:
            newly = [e for e in active if e not in self._active]
            for e in newly:
                e.reset()
            self._active = active

    def reload(self, engine: Optional[str] = None, nvidia_dir: Optional[str] = None,
               strict: Optional[bool] = None) -> None:
        """Drop cached effect instances (e.g. after models were downloaded or the engine changed)."""
        with self._lock:
            if engine is not None:
                self.engine = engine
            if nvidia_dir is not None:
                self.nvidia_dir = nvidia_dir
            if strict is not None:
                self.strict = strict
            for e in {id(e): e for e in self._effects.values()}.values():
                close = getattr(e, "close", None)
                if close:
                    close()
            self._effects = {}
            self._active = []
            self._standins = {}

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
        if self.paused:                         # nothing ran, whichever engine each effect has
            return {eid: engines.loading(self.paused) for eid in self._effects}
        for eid, e in self._effects.items():
            if getattr(e, "backend", "") == engines.NVIDIA:
                standin = self._standins.get(id(e))
                if standin is not None and time.monotonic() - standin[1] < 2.0:
                    # its blocks are going through the stand-in: say so, not "NVIDIA"
                    info[eid] = engines.loading(standin[2], None if self.strict else "OpenBroadcast's model")
                    continue
                detail = getattr(e, "model_name", "")
                if getattr(e, "covers", None):
                    detail += ", one model for noise and echo"
                info[eid] = engines.info(engines.NVIDIA, detail)
                continue
            if getattr(e, "backend", "") == engines.FAILED:
                info[eid] = (engines.loading(str(e.reason)) if isinstance(e.reason, LoadingReason)
                             else engines.failed(e.reason))
                continue
            if hasattr(e, "_nr") and hasattr(e, "_dr"):   # studio voice: its two stages
                detail = (f"{names.get(e._nr.backend, e._nr.backend)} + "
                          f"{names.get(e._dr.backend, e._dr.backend)} + voice shaping")
            else:
                b = getattr(e, "backend", "dsp")
                detail = names.get(b, b)
            why = getattr(e, "nvidia_fallback", None)
            info[eid] = (engines.loading(str(why), detail) if isinstance(why, LoadingReason)
                         else engines.info(engines.OPEN, detail, why))
        return info

    def process(self, x: np.ndarray) -> np.ndarray:
        with self._lock:
            chain = list(self._active)
        if self.bypass or self.paused or not chain:
            return x
        from ..core import engines
        y = x
        for e in chain:
            try:
                y = e.process(y)
            except engines.NotReady as why:
                # NVIDIA's runtime is loading a model for another effect, or is busy, and did not
                # answer in time for this block. Not a failure: the effect keeps its model and is
                # asked again with the next block; this one goes through what the mode allows.
                y = self._stand_in(e, str(why) or BUSY_REASON).process(y)
            except Exception as err:  # noqa: BLE001
                if getattr(e, "backend", "") != "nvidia-maxine":
                    raise
                y = self._replace_failed(e, err).process(y)
        return y

    def _stand_in(self, busy, why: str = BUSY_REASON):
        """What processes a block in place of an NVIDIA effect that is waiting for its runtime.
        NVIDIA preferred: OpenBroadcast's model for each effect it covers, built the first time it
        is needed. NVIDIA only: nothing (the block passes unchanged). `why`: what the runtime
        said, for the effect's card."""
        have = self._standins.get(id(busy))
        if have is None:
            ids = getattr(busy, "covers", None) or (busy.effect_id,)
            params = getattr(busy, "params", None) or {}
            effects = []
            for eid in ids:
                if self.strict:
                    eff = UnavailableEffect(eid, LoadingReason(why))
                else:
                    eff = _open_effect(eid, self.allow_download)
                    eff.nvidia_fallback = LoadingReason(why)
                eff.configure(params)
                eff.reset()
                effects.append(eff)
            log.info("%s: %s; %s meanwhile", ", ".join(ids), why,
                     "not processing" if self.strict else "OpenBroadcast's model")
            have = [_Sequence(effects), 0.0, why]
            self._standins[id(busy)] = have
        have[1], have[2] = time.monotonic(), why
        return have[0]

    def _replace_failed(self, failed, err: Exception):
        """NVIDIA's runtime failed mid-stream. NVIDIA preferred: OpenBroadcast's model takes over
        the effect and reports why, rather than the route going silent or the failure being hidden.
        NVIDIA only: the effect stops processing and reports the failure. A combined model is
        replaced by one effect per effect it covered. Returns what now stands in its place, as one
        object with process()."""
        reason = f"NVIDIA call failed: {type(err).__name__}: {err}"
        ids = getattr(failed, "covers", None) or (failed.effect_id,)
        params = getattr(failed, "params", None) or {}
        repl = []
        for eid in ids:
            if self.strict:
                log.warning("%s: %s; NVIDIA only mode, so not processing", eid, reason)
                eff = UnavailableEffect(eid, reason)
            else:
                log.warning("%s: %s; switching to OpenBroadcast's", eid, reason)
                eff = _open_effect(eid, self.allow_download)
                eff.nvidia_fallback = reason
            eff.configure(params)
            eff.reset()
            repl.append(eff)
        with self._lock:
            for eid, eff in zip(ids, repl):
                self._effects[eid] = eff
            new_active = []
            for a in self._active:
                new_active.extend(repl if a is failed else [a])
            self._active = new_active
        try:
            failed.close()
        except Exception:  # noqa: BLE001
            pass
        return _Sequence(repl)


class _Sequence:
    def __init__(self, effects):
        self.effects = effects

    def process(self, x):
        for e in self.effects:
            x = e.process(x)
        return x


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
