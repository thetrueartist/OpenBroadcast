"""Real-time audio routes: capture -> effect chain -> playback.

Microphone route : physical mic          -> chain -> virtual cable / null sink
Speaker route    : virtual speaker input -> chain -> physical speakers/headset

Each route uses independent PortAudio input and output streams (devices run
on different clocks), a processing thread working in 10 ms hops, and an
adaptive resampler that keeps the output FIFO at its target fill so clock
drift never accumulates into latency or dropouts.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque
from typing import Callable, Optional

import numpy as np

from ..core.log import get_logger
from . import devices as devmod
from .effects import HOP, SR, AudioChain

log = get_logger("audio.engine")
sd = devmod.sd


class Fifo:
    """Thread-safe float32 sample FIFO."""

    def __init__(self, capacity: int):
        self.buf = np.zeros(capacity, np.float32)
        self.cap = capacity
        self.r = 0
        self.n = 0
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)

    def __len__(self) -> int:
        return self.n

    def write(self, x: np.ndarray) -> None:
        with self.lock:
            m = len(x)
            if m > self.cap:
                x = x[-self.cap:]
                m = self.cap
            overflow = max(0, self.n + m - self.cap)
            if overflow:
                self.r = (self.r + overflow) % self.cap
                self.n -= overflow
            w = (self.r + self.n) % self.cap
            first = min(m, self.cap - w)
            self.buf[w:w + first] = x[:first]
            if first < m:
                self.buf[:m - first] = x[first:]
            self.n += m
            self.cv.notify_all()

    def read(self, m: int, pad: bool = True) -> Optional[np.ndarray]:
        with self.lock:
            if self.n < m and not pad:
                return None
            k = min(m, self.n)
            out = np.zeros(m, np.float32)
            first = min(k, self.cap - self.r)
            out[:first] = self.buf[self.r:self.r + first]
            if first < k:
                out[first:k] = self.buf[:k - first]
            self.r = (self.r + k) % self.cap
            self.n -= k
            return out

    def wait_for(self, m: int, timeout: float) -> bool:
        with self.cv:
            return self.cv.wait_for(lambda: self.n >= m, timeout)

    def clear(self) -> None:
        with self.lock:
            self.r = 0
            self.n = 0


class DriftResampler:
    """Linear-interpolating resampler whose ratio follows a FIFO fill target."""

    def __init__(self):
        self.pos = 1.0  # read position inside [last, *block]; 1.0 = first sample of the block
        self.last = 0.0
        self.ratio = 1.0
        self.integ = 0.0

    def update(self, fill: int, target: int) -> None:
        err = (fill - target) / max(target, 1)
        self.integ = float(np.clip(self.integ + err * 0.002, -0.004, 0.004))
        self.ratio = float(np.clip(1.0 + 0.004 * err + self.integ, 0.99, 1.01))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if abs(self.ratio - 1.0) < 1e-5:
            self.last = float(x[-1])
            return x
        src = np.concatenate([[self.last], x])
        n_out = int((len(x) - self.pos) / self.ratio)
        t = self.pos + np.arange(n_out) * self.ratio
        y = np.interp(t, np.arange(len(src)), src).astype(np.float32)
        self.pos = (self.pos + n_out * self.ratio) - len(x)
        self.last = float(x[-1])
        return y


def _hostapi_extra(kind: str):
    if sd is None or sys.platform != "win32":
        return None
    try:
        return sd.WasapiSettings(auto_convert=True)
    except Exception:  # noqa: BLE001
        return None


def _pulse_portaudio_index(kind: str) -> Optional[int]:
    if sd is None:
        return None
    try:
        for i, d in enumerate(sd.query_devices()):
            ch = d["max_input_channels"] if kind == "input" else d["max_output_channels"]
            if ch > 0 and d["name"] in ("pulse", "pipewire"):
                return i
        for i, d in enumerate(sd.query_devices()):
            ch = d["max_input_channels"] if kind == "input" else d["max_output_channels"]
            if ch > 0 and d["name"] == "default":
                return i
    except Exception:  # noqa: BLE001
        pass
    return None


def _alternate_indices(kind: str, dev: devmod.AudioDevice) -> list[int]:
    """Same physical device through other host APIs (they resample for us)."""
    if sd is None or sys.platform != "win32":
        return []
    out = []
    prefix = dev.name[:28].lower()
    try:
        apis = sd.query_hostapis()
        for i, d in enumerate(sd.query_devices()):
            ch = d["max_input_channels"] if kind == "input" else d["max_output_channels"]
            api = apis[d["hostapi"]]["name"]
            if ch > 0 and i != dev.index and api in ("Windows DirectSound", "MME") and \
                    d["name"].lower().startswith(prefix[:min(len(prefix), 28)]):
                out.append(i)
    except Exception:  # noqa: BLE001
        pass
    # DirectSound before MME (lower latency)
    return sorted(out, key=lambda i: 0 if sd.query_hostapis(sd.query_devices(i)["hostapi"])["name"]
                  == "Windows DirectSound" else 1)


def open_stream(kind: str, dev: Optional[devmod.AudioDevice], callback, channels: int):
    """Open a PortAudio stream on ``dev`` (handles PulseAudio routing on Linux
    and falls back to DirectSound/MME when WASAPI rejects 48 kHz)."""
    if sd is None:
        raise RuntimeError("PortAudio / sounddevice is not available")
    env_key = "PULSE_SOURCE" if kind == "input" else "PULSE_SINK"
    old = os.environ.get(env_key)
    index = None
    if dev is not None and dev.pulse_name:
        index = _pulse_portaudio_index(kind)
        os.environ[env_key] = dev.pulse_name
    elif dev is not None:
        index = dev.index
    cls = sd.InputStream if kind == "input" else sd.OutputStream

    def _open(idx, extra):
        s = cls(samplerate=SR, blocksize=HOP, device=idx, channels=channels, dtype="float32",
                latency="low", callback=callback, extra_settings=extra)
        s.start()
        return s
    try:
        try:
            return _open(index, _hostapi_extra(kind))
        except Exception as first:  # noqa: BLE001
            if dev is None or dev.pulse_name:
                raise
            for alt in _alternate_indices(kind, dev):
                try:
                    log.info("WASAPI open failed for %s (%s); using host API fallback", dev.name, first)
                    return _open(alt, None)
                except Exception:  # noqa: BLE001
                    continue
            raise
    finally:
        if dev is not None and dev.pulse_name:
            if old is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old


class DelayLine:
    """Fixed sample delay that can be re-sized (resets on size change)."""

    def __init__(self, n: int = 0):
        self.n = -1
        self.set(n)

    def set(self, n: int) -> None:
        if n != self.n:
            self.n = n
            self.buf = np.zeros(n, np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return x
        cat = np.concatenate([self.buf, x])
        self.buf = cat[len(x):]
        return cat[:len(x)]


class AudioRoute:
    def __init__(self, name: str, chain: AudioChain, stereo: bool = False):
        self.name = name
        self.chain = chain
        self.stereo = stereo  # keep the stereo image: AI on mid, side follows the mid gain
        self.in_fifo = Fifo(SR * 2)
        self.out_fifo = Fifo(SR * 2)
        self.side_in = Fifo(SR * 2)
        self.side_out = Fifo(SR * 2)
        self._side_delay = DelayLine()
        self._mid_delay = DelayLine()
        self._side_gain = 1.0
        self.side_resampler = DriftResampler()
        self.resampler = DriftResampler()
        self.target_fill = HOP * 2  # adapts between 2 and 6 hops depending on device jitter
        self._underrun_mark = 0
        self._stable_since = time.monotonic()
        self._adapt_t = time.monotonic()
        self._in_stream = None
        self._out_stream = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.input_device: Optional[devmod.AudioDevice] = None
        self.output_device: Optional[devmod.AudioDevice] = None
        self.in_level = -120.0
        self.out_level = -120.0
        self.in_peak = -120.0
        self.errors: deque = deque(maxlen=20)
        self.taps: list[Callable[[np.ndarray, np.ndarray], None]] = []
        self.injector: Optional[Callable[[int], Optional[np.ndarray]]] = None
        self.monitor_fifo: Optional[Fifo] = None
        self.underruns = 0
        self.load = 0.0
        self._out_channels = 2
        self.running = False

    # ---------------------------------------------------------- callbacks
    def _in_cb(self, indata, frames, t, status):
        if status:
            self.errors.append(str(status))
        two = indata.ndim == 2 and indata.shape[1] > 1
        mono = indata.mean(axis=1) if two else indata.reshape(-1)
        self.in_fifo.write(mono.astype(np.float32, copy=False))
        if self.stereo:
            side = (0.5 * (indata[:, 0] - indata[:, 1])) if two else np.zeros(frames, np.float32)
            self.side_in.write(side.astype(np.float32, copy=False))

    def _out_cb(self, outdata, frames, t, status):
        if status:
            self.errors.append(str(status))
        if len(self.out_fifo) < frames:
            self.underruns += 1
        x = self.out_fifo.read(frames)
        if self.stereo and outdata.shape[1] >= 2:
            sd_ = self.side_out.read(frames)
            outdata[:, 0] = x + sd_
            outdata[:, 1] = x - sd_
            if outdata.shape[1] > 2:
                outdata[:, 2:] = x[:, None]
        else:
            outdata[:] = x[:, None]

    def _process_side(self, mid_in: np.ndarray, mid_out: np.ndarray, side: np.ndarray) -> np.ndarray:
        """Delay the side channel like the chain and apply the chain's broadband gain to it."""
        lat = self.chain.latency if not self.chain.bypass else 0
        self._side_delay.set(lat)
        self._mid_delay.set(lat)
        side_d = self._side_delay(side)
        mid_d = self._mid_delay(mid_in)
        if lat == 0 and mid_out is mid_in:
            g = 1.0
        else:
            e_in = float(np.mean(mid_d * mid_d)) + 1e-9
            e_out = float(np.mean(mid_out * mid_out)) + 1e-9
            g = min(1.0, (e_out / e_in) ** 0.5)
        g0 = self._side_gain
        self._side_gain = 0.6 * g0 + 0.4 * g
        return side_d * np.linspace(g0, self._side_gain, len(side_d), dtype=np.float32)

    # ---------------------------------------------------------- processing
    def _loop(self):
        while not self._stop.is_set():
            inj = self.injector
            if inj is not None:
                block = inj(HOP)
                if block is None:
                    self.injector = None
                    continue
                # keep real time while injecting test material
                time.sleep(max(0.0, (len(self.out_fifo) - self.target_fill) / SR))
                self.in_fifo.read(HOP)  # discard live input
                side = np.zeros(HOP, np.float32)
                if self.stereo:
                    self.side_in.read(HOP)
            else:
                if not self.in_fifo.wait_for(HOP, 0.1):
                    continue
                block = self.in_fifo.read(HOP)
                side = self.side_in.read(HOP) if self.stereo else None
            t0 = time.perf_counter()
            try:
                out = self.chain.process(block)
            except Exception as e:  # noqa: BLE001
                log.exception("%s chain failed", self.name)
                self.errors.append(f"chain: {e}")
                out = block
            self.load = 0.9 * self.load + 0.1 * ((time.perf_counter() - t0) / (HOP / SR))
            self.in_level = 0.7 * self.in_level + 0.3 * _db(block)
            self.in_peak = max(_peak_db(block), self.in_peak - 1.5)
            self.out_level = 0.7 * self.out_level + 0.3 * _db(out)
            for tap in list(self.taps):
                try:
                    tap(block, out)
                except Exception:  # noqa: BLE001
                    pass
            self._adapt_latency()
            self.resampler.update(len(self.out_fifo), self.target_fill)
            if self.stereo:
                side_out = self._process_side(block, out, side)
                self.side_resampler.ratio = self.resampler.ratio
                self.side_out.write(self.side_resampler(side_out))
            self.out_fifo.write(self.resampler(out))
            if self.monitor_fifo is not None:
                self.monitor_fifo.write(out)

    def _adapt_latency(self) -> None:
        now = time.monotonic()
        if now - self._adapt_t < 1.0 or self._out_stream is None:
            return
        self._adapt_t = now
        new_underruns = self.underruns - self._underrun_mark
        self._underrun_mark = self.underruns
        if new_underruns >= 2 and self.target_fill < HOP * 6:
            self.target_fill += HOP
            self._stable_since = now
            log.info("%s: output jitter, raising buffer to %d ms", self.name, 1000 * self.target_fill // SR)
        elif new_underruns:
            self._stable_since = now
        elif now - self._stable_since > 60 and self.target_fill > HOP * 2:
            self.target_fill -= HOP // 2
            self._stable_since = now

    # ---------------------------------------------------------- lifecycle
    def start(self, input_device: Optional[devmod.AudioDevice], output_device: Optional[devmod.AudioDevice],
              allow_null_output: bool = True) -> None:
        self.stop()
        self.input_device, self.output_device = input_device, output_device
        self._stop.clear()
        self.in_fifo.clear()
        self.out_fifo.clear()
        self.side_in.clear()
        self.side_out.clear()
        self.out_fifo.write(np.zeros(self.target_fill, np.float32))
        if self.stereo:
            self.side_out.write(np.zeros(self.target_fill, np.float32))
            self.side_resampler = DriftResampler()
            self.resampler = DriftResampler()
        try:
            in_ch = 1 if input_device is None else max(1, min(2, input_device.channels))
            self._in_stream = open_stream("input", input_device, self._in_cb, in_ch)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"input: {e}")
            log.error("%s: cannot open input %s: %s", self.name, input_device and input_device.name, e)
            self._in_stream = None
        if output_device is not None or not allow_null_output:
            try:
                self._out_channels = 2 if output_device is None else max(1, min(2, output_device.channels))
                self._out_stream = open_stream("output", output_device, self._out_cb, self._out_channels)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"output: {e}")
                log.error("%s: cannot open output %s: %s", self.name, output_device and output_device.name, e)
                self._out_stream = None
        else:
            # no virtual device: keep draining so taps / meters keep working
            self._out_stream = None
            threading.Thread(target=self._null_drain, daemon=True).start()
        self._thread = threading.Thread(target=self._loop, name=f"audio-{self.name}", daemon=True)
        self._thread.start()
        self.running = True
        log.info("%s route started: %s -> %s", self.name, input_device and input_device.name,
                 output_device and output_device.name)

    def _null_drain(self):
        while not self._stop.is_set():
            time.sleep(HOP / SR)
            self.out_fifo.read(HOP)
            if self.stereo:
                self.side_out.read(HOP)

    def stop(self) -> None:
        self._stop.set()
        for s in (self._in_stream, self._out_stream):
            if s is not None:
                try:
                    s.stop()
                    s.close()
                except Exception:  # noqa: BLE001
                    pass
        self._in_stream = self._out_stream = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None
        self.running = False

    def status(self) -> dict:
        return {"running": self.running, "input": self.input_device and self.input_device.name,
                "output": self.output_device and self.output_device.name, "inLevelDb": round(self.in_level, 1),
                "outLevelDb": round(self.out_level, 1), "load": round(self.load, 3),
                "latencyMs": round(1000 * (self.chain.latency + self.target_fill + 2 * HOP) / SR, 1),
                "underruns": self.underruns, "effects": self.chain.active_ids,
                # which engine runs each effect: an OpenBroadcast backend, or "nvidia-maxine"
                "engines": self.chain.backend_info(),
                "errors": list(self.errors)[-3:]}


def _db(x: np.ndarray) -> float:
    return 10 * float(np.log10(np.mean(x * x) + 1e-12))


def _peak_db(x: np.ndarray) -> float:
    return 20 * float(np.log10(np.max(np.abs(x)) + 1e-9))


class Recorder:
    """Records raw + processed audio from a route tap (mic test)."""

    def __init__(self, max_seconds: float = 30.0):
        self.max = int(max_seconds * SR)
        self.raw: list[np.ndarray] = []
        self.proc: list[np.ndarray] = []
        self.n = 0
        self.active = False

    def tap(self, raw: np.ndarray, proc: np.ndarray) -> None:
        if not self.active:
            return
        self.raw.append(raw.copy())
        self.proc.append(proc.copy())
        self.n += len(raw)
        if self.n >= self.max:
            self.active = False

    def start(self) -> None:
        self.raw, self.proc, self.n, self.active = [], [], 0, True

    def stop(self) -> tuple[np.ndarray, np.ndarray]:
        self.active = False
        raw = np.concatenate(self.raw) if self.raw else np.zeros(0, np.float32)
        proc = np.concatenate(self.proc) if self.proc else np.zeros(0, np.float32)
        return raw, proc

    @property
    def seconds(self) -> float:
        return self.n / SR


class Player:
    """Plays a buffer to an output device (non-blocking)."""

    def __init__(self):
        self._stream = None
        self._buf = np.zeros(0, np.float32)
        self._pos = 0
        self.on_done: Optional[Callable[[], None]] = None
        self.playing = False

    def play(self, audio: np.ndarray, device: Optional[devmod.AudioDevice] = None) -> None:
        self.stop()
        self._buf = np.asarray(audio, np.float32)
        self._pos = 0
        self.playing = True

        def cb(outdata, frames, t, status):
            chunk = self._buf[self._pos:self._pos + frames]
            outdata[:len(chunk)] = chunk[:, None]
            outdata[len(chunk):] = 0
            self._pos += frames
            if self._pos >= len(self._buf):
                raise sd.CallbackStop

        def finished():
            self.playing = False
            if self.on_done:
                self.on_done()

        self._stream = open_stream("output", device, cb, 1)
        self._stream.finished_callback = finished  # type: ignore[attr-defined]

    @property
    def position(self) -> float:
        return self._pos / SR

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
        self._stream = None
        self.playing = False


class LiveMonitor:
    """Plays a route's audio to an output device as it is processed (the mic test's "Listen"): the
    route's tap feeds a short queue that the output stream drains. When the output falls behind,
    the oldest audio is dropped rather than letting the delay grow."""

    def __init__(self, max_ms: float = 200.0):
        self.use_processed = True
        self._max = int(SR * max_ms / 1000)
        self._q: deque = deque()
        self._pending = np.zeros(0, np.float32)
        self._queued = 0
        self._lock = threading.Lock()
        self._stream = None

    @property
    def active(self) -> bool:
        return self._stream is not None

    def tap(self, raw: np.ndarray, proc: np.ndarray) -> None:
        if self._stream is None:
            return
        x = np.asarray(proc if self.use_processed else raw, np.float32).copy()
        with self._lock:
            self._q.append(x)
            self._queued += len(x)
            while self._queued > self._max and self._q:
                self._queued -= len(self._q.popleft())

    def fill(self, frames: int) -> np.ndarray:
        """The next `frames` samples (silence where none have arrived)."""
        out = np.zeros(frames, np.float32)
        i = 0
        with self._lock:
            while i < frames:
                if not len(self._pending):
                    if not self._q:
                        break
                    self._pending = self._q.popleft()
                    self._queued -= len(self._pending)
                take = min(frames - i, len(self._pending))
                out[i:i + take] = self._pending[:take]
                self._pending = self._pending[take:]
                i += take
        return out

    def start(self, device: Optional[devmod.AudioDevice] = None) -> None:
        self.stop()

        def cb(outdata, frames, t, status):
            outdata[:, 0] = self.fill(frames)
        self._stream = open_stream("output", device, cb, 1)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
        self._stream = None
        with self._lock:
            self._q.clear()
            self._pending = np.zeros(0, np.float32)
            self._queued = 0


class BufferInjector:
    """Feeds a buffer through a route in place of live input (speaker test)."""

    def __init__(self, audio: np.ndarray, loop: bool = False):
        self.audio = np.asarray(audio, np.float32)
        self.pos = 0
        self.loop = loop

    def __call__(self, n: int) -> Optional[np.ndarray]:
        if self.pos >= len(self.audio):
            if not self.loop:
                return None
            self.pos = 0
        out = self.audio[self.pos:self.pos + n]
        self.pos += n
        if len(out) < n:
            out = np.concatenate([out, np.zeros(n - len(out), np.float32)])
        return out
