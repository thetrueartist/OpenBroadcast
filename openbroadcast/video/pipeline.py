"""Live camera pipeline: capture -> effects -> (frame generation) -> outputs."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional

import cv2
import numpy as np

from ..core import catalog, engines
from ..core.log import get_logger
from . import effects as fx
from .camera import CameraCapture, CameraInfo, placeholder_frame
from .vcam import VirtualCamera
from .vision import VisionHub

log = get_logger("video.pipeline")


def frame_budget_ms(delivered_fps: float, nominal_fps: float) -> float:
    """What the camera gives a frame: the rate it delivers at once that is measured, else the one
    it was opened at; between a thirtieth and a tenth of a second."""
    fps = delivered_fps if delivered_fps and delivered_fps > 1 else (nominal_fps or 30.0)
    return min(100.0, max(1000.0 / 30, 1000.0 / max(fps, 1.0)))


class EffectRunner:
    """Applies the enabled camera effects (except frame generation) to frames."""

    #: (the NVIDIA engine a chain failed on, when): chains are tried on it again after RETRY_AFTER s
    _chain_failed = None
    RETRY_AFTER = 20.0

    def __init__(self, hub: Optional[VisionHub] = None, realtime: bool = True):
        self.hub = hub or VisionHub()
        self.realtime = realtime
        self._effects: dict[str, fx.VideoEffect] = {}
        self._enabled: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.timings: dict[str, float] = {}
        self.errors: deque = deque(maxlen=20)
        self.last_alpha: Optional[np.ndarray] = None
        #: what the camera gives a frame, ms: an effect that steps down when it is too slow measures
        #: itself against this, not against thirty frames a second the camera may not be sending
        self.frame_budget_ms = 1000.0 / 30
        #: why no effect runs for now ("" when they do): the hardware test has the GPU to itself.
        #: The frame passes unchanged, and every effect says why.
        self.paused = ""

    def effect(self, effect_id: str):
        """The effect's object, once it has been switched on here (None before)."""
        return self._effects.get(effect_id)

    def update(self, enabled: dict[str, dict]) -> None:
        with self._lock:
            new = {k: v for k, v in enabled.items() if k != "video_frame_generation"}
            for eid, params in new.items():
                eff = self._effects.get(eid)
                if eff is None:
                    eff = fx.create_effect(eid)
                    if hasattr(eff, "realtime"):       # effects that give way to a live camera
                        eff.realtime = self.realtime
                    self._effects[eid] = eff
                    eff.reset()
                elif eid not in self._enabled:
                    eff.reset()
                eff.configure(params)
            if any(k in new for k in ("background_blur", "background_replace", "background_remove")):
                pass
            self._enabled = new

    @property
    def enabled_ids(self) -> list[str]:
        return [e for e in catalog.CAMERA_PIPELINE_ORDER if e in self._enabled]

    def engine_info(self) -> dict:
        """{effect id: engine info (openbroadcast.core.engines)} for the enabled effects."""
        with self._lock:
            effs = {e: self._effects[e] for e in self._enabled if e in self._effects}
        if self.paused:
            return {eid: engines.loading(self.paused) for eid in effs}
        return {eid: eff.engine_info(self.hub) for eid, eff in effs.items()}

    def output_size(self, w: int, h: int) -> tuple[int, int]:
        if "video_super_resolution" in self._enabled:
            sr = self._effects.get("video_super_resolution")
            if isinstance(sr, fx.SuperResolution):
                s = sr.output_size(w, h)
                if s:
                    return s
        return w, h

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        if self.paused:
            return frame, None
        with self._lock:
            order = [e for e in catalog.CAMERA_PIPELINE_ORDER if e in self._enabled]
            effs = [(e, self._effects[e]) for e in order]
        for _eid, e in effs:
            if hasattr(e, "frame_budget_ms"):
                e.frame_budget_ms = self.frame_budget_ms
        ctx = self.hub.context(frame)
        ctx.mode = next((e.mode for _eid, e in effs if isinstance(e, fx.Background)), None)
        out = frame
        strict = bool(getattr(self.hub, "strict", False) and getattr(self.hub, "nvidia_requested", False))
        groups = self._chain_groups(effs) if getattr(self.hub, "nvidia_requested", False) else {}
        chained: set = set()
        for eid, eff in effs:
            if eid in chained:
                continue
            # a run of NVIDIA effects, in one GPU pass. When another effect has had this frame's
            # matte made already, the pass takes NVIDIA's from where its runtime kept it; a lone
            # background effect is left to itself only when that matte is not NVIDIA's.
            if eid in groups and (len(groups[eid]) > 1 or not ctx._mask_done or ctx.has_matte8()):
                ctx.frame = out
                done = self._run_chain(groups[eid], ctx)
                if done:
                    chained |= done
                    out = ctx.frame
                    continue
            t0 = time.perf_counter()
            eff._strict = strict
            if strict:
                why = eff.strict_precheck(self.hub)
                if why:                         # NVIDIA only: nothing runs, the frame passes unchanged
                    eff.last_engine = engines.failed(why)
                    continue
            try:
                res = eff.process(out, ctx)
                if res is not None:
                    out = res
                ctx.frame = out
            except engines.StrictLoading as e:       # NVIDIA only, its model still loading
                eff.last_engine = engines.loading(str(e))
            except fx.StrictRefusal as e:
                eff.last_engine = engines.failed(str(e))
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"{eid}: {e}")
                log.exception("effect %s failed", eid)
            self.timings[eid] = 0.8 * self.timings.get(eid, 0.0) + 0.2 * (time.perf_counter() - t0) * 1000
        alpha = ctx.alpha
        if alpha is not None and alpha.shape[:2] != out.shape[:2]:
            alpha = cv2.resize(alpha, (out.shape[1], out.shape[0]))
        self.last_alpha = alpha
        return out, alpha

    #: effects NVIDIA's runtime can run back to back on the GPU (MaxineVideo.chain)
    CHAINABLE = ("video_noise_removal", "background_blur", "background_replace", "background_remove",
                 "video_super_resolution")

    def _chain_groups(self, effs: list) -> dict:
        """{first effect id: [(id, effect), ...]} for each run of consecutive effects NVIDIA's
        runtime can run back to back on the GPU, when its runtime offers chain(): two or more
        effects, or one background effect, which is a matte and a blur or compositing step (two
        calls to the worker, and the frame uploaded twice, when it is not chained)."""
        maxine = getattr(self.hub, "maxine", None)
        if maxine is None or not hasattr(maxine, "chain"):
            return {}
        groups, cur = {}, []
        for eid, eff in effs + [(None, None)]:
            if eid in self.CHAINABLE:
                cur.append((eid, eff))
                continue
            if len(cur) >= 2 or (cur and isinstance(cur[0][1], fx.Background)):
                groups[cur[0][0]] = cur
            cur = []
        return groups

    def _run_chain(self, group: list, ctx) -> set:
        """One group as one chain: one upload, one download (and one call to the worker) per frame
        instead of one per effect. Returns the ids it processed, or nothing if the group cannot be
        chained or the chain fails; the per-effect path then runs it and falls back or reports the
        failure as usual."""
        maxine = getattr(self.hub, "maxine", None)
        frame = ctx.frame
        h, w = frame.shape[:2]
        failed = self._chain_failed
        if failed is not None and failed[0] is maxine and time.monotonic() - failed[1] < self.RETRY_AFTER:
            return set()
        plan = [(eid, eff, eff.chain_steps(w, h)) for eid, eff in group]
        if maxine is None or any(p is None for _, _, p in plan):
            return set()
        steps = [st for _, _, p in plan for st in p["steps"]]
        background = next((p["background"] for _, _, p in plan if p.get("background") is not None), None)
        want_matte = any(p.get("want_matte") for _, _, p in plan)
        resize = next((p["resize"] for _, _, p in plan if p.get("resize")), None)
        t0 = time.perf_counter()
        # an effect before this group had the frame's matte made (the key light): NVIDIA's runtime
        # still holds it on the GPU, and GreenScreen does not run a second time for one frame
        kept = ctx.matte8() if ctx.has_matte8() and any(op == "matte" for op, _ in steps) else None
        try:
            out = None
            if kept is not None:
                try:
                    out, matte = maxine.chain(frame, [(op, {**p, "kept": True} if op == "matte" else p)
                                                      for op, p in steps], background=background, matte=kept)
                    matte = kept
                except engines.MatteGone:            # not held any more: GreenScreen runs again
                    pass
            if out is None:
                out, matte = maxine.chain(frame, steps, background=background, want_matte=want_matte)
        except engines.NotReady:
            return set()            # a model is loading: each effect says so on its own, this frame
        except Exception as e:  # noqa: BLE001
            # each effect then runs, and reports, on its own; the chain is tried again after a while
            if failed is None or failed[0] is not maxine:
                log.warning("NVIDIA chain failed (%s); running the effects one at a time and trying the "
                            "chain again in %d s", e, self.RETRY_AFTER)
            self._chain_failed = (maxine, time.monotonic())
            return set()
        self._chain_failed = None
        if resize is not None:
            out = cv2.resize(out, resize, interpolation=cv2.INTER_LANCZOS4)
        names = ", ".join(p["detail"].split(",")[0] for _, _, p in plan)
        whole = (time.perf_counter() - t0) * 1000
        ms = whole / len(plan)
        for eid, eff, p in plan:
            if hasattr(eff, "took"):             # an effect that steps down when the pass is slow
                eff.took(whole, w, h)
            # with other effects: which ones shared the pass; alone, its own steps did
            eff.last_engine = engines.info(engines.NVIDIA, f"{p['detail']}; one GPU pass"
                                           + (f": {names}" if len(plan) > 1 else ""))
            if p.get("want_matte") and matte is not None:
                ctx.alpha = matte
                eff.last_alpha = matte
            self.timings[eid] = 0.8 * self.timings.get(eid, 0.0) + 0.2 * ms
        ctx.frame = out
        return {eid for eid, _, _ in plan}

    def reset(self) -> None:
        for e in self._effects.values():
            e.reset()
        self.hub.reset()


FrameCallback = Callable[[np.ndarray, Optional[np.ndarray], np.ndarray], None]


class VideoPipeline:
    def __init__(self, hub: Optional[VisionHub] = None, vcam: Optional[VirtualCamera] = None):
        self.capture = CameraCapture()
        self.runner = EffectRunner(hub)
        self.vcam = vcam or VirtualCamera()
        self.interp = fx.FrameInterpolator()
        self._framegen: Optional[dict] = None
        self.bypass = False  # camera section master switch off -> raw frames
        self.preview_callbacks: list[FrameCallback] = []
        self._thread: Optional[threading.Thread] = None
        self._out_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._outq: deque = deque()
        self._outcv = threading.Condition()
        self.last_output: Optional[np.ndarray] = None
        self.last_raw: Optional[np.ndarray] = None
        self.stats = {"inFps": 0.0, "outFps": 0.0, "procMs": 0.0}
        self.output_fps = 30.0
        self.running = False
        self.placeholder_size = (1280, 720)

    # ------------------------------------------------------------ control
    #: frame generation is OpenBroadcast's own (NVIDIA publishes no runtime for it)
    FRAMEGEN_STRICT = ("NVIDIA publishes no frame generation runtime; in NVIDIA only mode OpenBroadcast's "
                       "does not run")

    @property
    def framegen(self) -> Optional[dict]:
        """Frame generation's settings while it runs; None when it is off or in NVIDIA only mode."""
        if self._framegen and engines.strict(self.runner.hub):
            return None
        return self._framegen

    @framegen.setter
    def framegen(self, value: Optional[dict]) -> None:
        self._framegen = value

    def framegen_engine_info(self) -> Optional[dict]:
        """Which engine runs frame generation (None when it is off)."""
        if not self._framegen:
            return None
        hub = self.runner.hub
        if engines.strict(hub):
            return engines.failed(self.FRAMEGEN_STRICT)
        why = "NVIDIA publishes no runtime model for this effect" if getattr(hub, "nvidia_requested", False) else None
        return engines.info(engines.OPEN, "OpenBroadcast frame interpolation (optical flow)", why)

    def set_effects(self, enabled: dict[str, dict], section_on: bool = True) -> None:
        self.bypass = not section_on
        self.runner.update(enabled if section_on else {})
        self.framegen = enabled.get("video_frame_generation") if section_on else None
        if self.framegen:
            self.interp.set_model(str(self.framegen.get("model", "balanced")))

    def open_camera(self, info: Optional[CameraInfo], width: int, height: int, fps: float) -> bool:
        if info is None:
            self.capture.close()
            return False
        if self.framegen and fps >= 50:
            # like the original: generate 60 FPS from a lower-rate camera mode
            fps = fps / int(self.framegen.get("multiplier", 2))
        ok = self.capture.open(info, width, height, fps)
        self.runner.reset()
        return ok

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="video-proc", daemon=True)
        self._out_thread = threading.Thread(target=self._out_loop, name="video-out", daemon=True)
        self._thread.start()
        self._out_thread.start()
        self.running = True

    def stop(self) -> None:
        self._stop.set()
        with self._outcv:
            self._outcv.notify_all()
        for t in (self._thread, self._out_thread):
            if t is not None:
                t.join(timeout=1.5)
        self.capture.close()
        self.vcam.close()
        self.running = False

    # ------------------------------------------------------------ threads
    #: seconds between lines in the log that say how the camera is doing
    LOG_EVERY = 15.0

    def _log_timings(self) -> None:
        """One line in the application's log (and so in a hardware test export): the camera's mode,
        the frames a second in and out, the time of a frame and of each effect, the engine of
        each, and where NVIDIA's worker says its frames' time went."""
        if self.bypass or not self.runner.enabled_ids:
            return
        try:
            hub = self.runner.hub
            info = self.runner.engine_info()
            effects = ", ".join(
                f"{eid} {self.runner.timings.get(eid, 0.0):.1f} ms ["
                + (("loading: " + str(i["loading"])) if i.get("loading") else i.get("engine", "?")
                   + (f": {i.get('fallback') or i.get('error')}" if i.get("fallback") or i.get("error") else ""))
                + "]" for eid, i in info.items())
            worker = []
            for name, rt in (("video", getattr(hub, "maxine", None)), ("AR", getattr(hub, "maxine_ar", None))):
                stats = rt.stats() if rt is not None and hasattr(rt, "stats") else None
                if stats and stats.get("frames"):
                    worker.append(f"{name} " + ", ".join(f"{k} {v:g}" for k, v in stats.items()))
            # delivered: what the camera hands over; in: what the effects kept up with
            log.info("camera %dx%d@%.0f: %.1f fps delivered, %.1f fps in, %.1f fps out, %.1f ms a frame; %s%s",
                     self.capture.width, self.capture.height, self.capture.fps, self.capture.measured_fps,
                     self.stats["inFps"], self.stats["outFps"], self.stats["procMs"], effects,
                     ("; NVIDIA worker, ms a frame: " + "; ".join(worker)) if worker else "")
        except Exception:  # noqa: BLE001  (a diagnostic must not stop the camera)
            log.debug("camera timings not logged", exc_info=True)

    def _loop(self):
        seq = 0
        prev_out: Optional[np.ndarray] = None
        n_in = 0
        t_stat = time.monotonic()
        t_log = time.monotonic()
        while not self._stop.is_set():
            if not self.capture.is_open:
                w, h = self.placeholder_size
                ph = placeholder_frame(w, h, self.capture.error or "Camera output unavailable")
                self._emit_now(ph, None, ph, 30.0)
                time.sleep(1 / 15)
                prev_out = None
                continue
            frame, seq, ts = self.capture.read(seq, timeout=0.5)
            if frame is None:
                continue
            n_in += 1
            t0 = time.perf_counter()
            if self.bypass:
                out, alpha = frame, None
            else:
                self.runner.frame_budget_ms = frame_budget_ms(self.capture.measured_fps, self.capture.fps)
                out, alpha = self.runner.process(frame)
            self.stats["procMs"] = 0.85 * self.stats["procMs"] + 0.15 * (time.perf_counter() - t0) * 1000
            cam_fps = max(1.0, self.capture.fps or 30.0)
            fg = self.framegen
            if fg and prev_out is not None and prev_out.shape == out.shape:
                m = int(fg.get("multiplier", 2))
                ts_list = [j / m for j in range(1, m)]
                try:
                    mids = self.interp.interpolate(prev_out, out, ts_list)
                except Exception as e:  # noqa: BLE001
                    log.warning("frame generation failed: %s", e)
                    mids = []
                self._schedule(mids + [out], alpha, frame, cam_fps * m, 1.0 / cam_fps)
            else:
                self._emit_now(out, alpha, frame, cam_fps * (int(fg.get("multiplier", 2)) if fg else 1))
            prev_out = out
            now = time.monotonic()
            if now - t_stat >= 1.0:
                self.stats["inFps"] = n_in / (now - t_stat)
                n_in = 0
                t_stat = now
            if now - t_log >= self.LOG_EVERY:
                t_log = now
                self._log_timings()

    def _schedule(self, frames: list, alpha, raw, out_fps: float, span: float):
        now = time.monotonic()
        step = span / len(frames)
        with self._outcv:
            self._outq.clear()  # drop anything late
            for i, f in enumerate(frames):
                self._outq.append((now + i * step, f, alpha, raw, out_fps))
            self._outcv.notify_all()

    def _emit_now(self, frame, alpha, raw, out_fps):
        with self._outcv:
            self._outq.clear()
            self._outq.append((time.monotonic(), frame, alpha, raw, out_fps))
            self._outcv.notify_all()

    def _out_loop(self):
        n_out = 0
        t_stat = time.monotonic()
        while not self._stop.is_set():
            with self._outcv:
                if not self._outq:
                    self._outcv.wait(0.2)
                    continue
                when, frame, alpha, raw, fps = self._outq[0]
                delay = when - time.monotonic()
                if delay > 0.0005:
                    self._outcv.wait(delay)
                    continue
                self._outq.popleft()
            self.output_fps = fps
            self.last_output = frame
            self.last_raw = raw
            try:
                self.vcam.send(frame, fps)
            except Exception as e:  # noqa: BLE001
                log.debug("vcam send failed: %s", e)
            for cb in list(self.preview_callbacks):
                try:
                    cb(frame, alpha, raw)
                except Exception:  # noqa: BLE001
                    log.exception("preview callback failed")
            n_out += 1
            now = time.monotonic()
            if now - t_stat >= 1.0:
                self.stats["outFps"] = n_out / (now - t_stat)
                n_out = 0
                t_stat = now

    # ------------------------------------------------------------ helpers
    def snapshot(self, path: str) -> bool:
        f = self.last_output
        if f is None:
            return False
        return bool(cv2.imwrite(path, f))

    def status(self) -> dict:
        return {"running": self.running, "camera": self.capture.info.name if self.capture.info else None,
                "resolution": [self.capture.width, self.capture.height], "cameraFps": self.capture.fps,
                "measuredFps": round(self.capture.measured_fps, 1), "inFps": round(self.stats["inFps"], 1),
                "outFps": round(self.stats["outFps"], 1), "procMs": round(self.stats["procMs"], 1),
                "effects": self.runner.enabled_ids + (["video_frame_generation"] if self.framegen else []),
                "effectMs": {k: round(v, 1) for k, v in self.runner.timings.items()},
                "segmenter": self.runner.hub.segmenter_backend,
                "matte": self.runner.hub.matte_backend,
                # per effect: the engine that processed its last frame (openbroadcast.core.engines)
                "engines": self.runner.engine_info(),
                "virtualCamera": self.vcam.device_name,
                "virtualCameraError": self.vcam.error, "error": self.capture.error}
