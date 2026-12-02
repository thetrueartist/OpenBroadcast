"""Offline file processing ("Files" page): apply camera and microphone effects
to media files through a pausable queue. Job shapes match the agent contract."""
from __future__ import annotations

import os
import random
import re
import string
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..core import catalog
from ..core.log import get_logger
from ..core.paths import default_output_dir
from ..i18n import tr

log = get_logger("files")

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXT = {".m4a", ".mp3", ".wav", ".flac", ".aac", ".ogg"}
SUPPORTED_EXT = VIDEO_EXT | AUDIO_EXT
TERMINAL = {"completed", "failed", "cancelled"}


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return "ffmpeg"


_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


@dataclass
class MediaInfo:
    kind: str  # video | audio
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frames: int = 0
    duration: float = 0.0
    has_audio: bool = False
    audio_rate: int = 0
    fragmented: bool = False


def probe(path: str) -> MediaInfo:
    """Inspect a media file with ffmpeg (stderr banner parsing)."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path], capture_output=True, text=True,
                       creationflags=_NO_WINDOW, timeout=30)
    txt = r.stderr
    if "Invalid data found" in txt or "No such file" in txt:
        raise ValueError("Unsupported or unreadable media file")
    info = MediaInfo(kind="audio")
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", txt)
    if m:
        info.duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    for line in txt.splitlines():
        if "Video:" in line and "attached pic" not in line and info.kind != "video":
            mm = re.search(r", (\d{2,5})x(\d{2,5})", line)
            if mm:
                info.kind = "video"
                info.width, info.height = int(mm.group(1)), int(mm.group(2))
            mf = re.search(r"(\d+(?:\.\d+)?) fps", line) or re.search(r"(\d+(?:\.\d+)?) tbr", line)
            if mf:
                info.fps = float(mf.group(1))
        if "Audio:" in line:
            info.has_audio = True
            ma = re.search(r"(\d{4,6}) Hz", line)
            if ma:
                info.audio_rate = int(ma.group(1))
    if info.kind == "video":
        info.fps = info.fps or 30.0
        info.frames = int(round(info.duration * info.fps)) if info.duration else 0
    elif not info.has_audio:
        raise ValueError("Unsupported file. No audio or video track")
    return info


def _job_id(prefix: str) -> str:
    return f"{prefix}-{int(time.time() * 1000)}-{''.join(random.choices(string.ascii_lowercase + string.digits, k=6))}"


@dataclass
class Job:
    id: str
    batchId: str
    sourcePath: str
    outputPath: str
    mediaKind: str
    effects: list
    params: dict
    skippedEffects: list = field(default_factory=list)
    status: str = "queued"
    progress: float = 0.0
    errorMessage: str = ""
    recovery: str = ""
    reason: str = ""
    createdAt: int = field(default_factory=lambda: int(time.time() * 1000))
    startedAt: Optional[float] = None
    finishedAt: Optional[float] = None
    owns_output: bool = False

    def public(self) -> dict:
        d = {"id": self.id, "batchId": self.batchId, "status": self.status, "progress": round(self.progress, 4),
             "sourcePath": self.sourcePath, "outputPath": self.outputPath, "mediaKind": self.mediaKind,
             "effects": list(self.effects), "createdAt": self.createdAt}
        if self.skippedEffects:
            d["skippedEffects"] = list(self.skippedEffects)
        if self.errorMessage:
            d["errorMessage"] = self.errorMessage
        if self.recovery:
            d["recovery"] = self.recovery
        if self.reason:
            d["reason"] = self.reason
        return d


def _local_path(value: str, name: str) -> None:
    """Paths from the agent API must be absolute local paths: not relative (resolved against the
    app's working folder), and not network (UNC or device) paths, which would make Windows contact a
    host the caller chooses and send it the user's credentials."""
    if not isinstance(value, str) or not value:
        raise FileError(-33001, f"{name} must be a non-empty string")
    if value.startswith(("\\\\", "//")):
        raise FileError(-33001, f"{name}: network (UNC) and device paths are not allowed")
    if not os.path.isabs(value):
        raise FileError(-33001, f"{name} must be an absolute local path")


class FileError(Exception):
    def __init__(self, code: int, message: str, data: Optional[dict] = None):
        super().__init__(message)
        self.code = code
        self.data = data or {}


class Cancelled(Exception):
    pass


class FileProcessor:
    def __init__(self, engine=None):
        self.engine = engine
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self.version = 0  # bumps on job status / pause changes only
        self.paused = False
        self._current: Optional[Job] = None
        self._abort = threading.Event()
        self._shutdown = False
        self._listeners: list[Callable[[str, Any], None]] = []
        self._worker = threading.Thread(target=self._run, name="file-processor", daemon=True)
        self._worker.start()

    # -------------------------------------------------------------- events
    def subscribe(self, fn: Callable[[str, Any], None]):
        self._listeners.append(fn)

    def _emit(self, topic: str, payload: Any = None) -> None:
        for fn in list(self._listeners):
            try:
                fn(topic, payload)
            except Exception:  # noqa: BLE001
                pass
        if self.engine is not None:
            self.engine.emit(topic, payload)

    def _bump(self) -> None:
        with self._cv:
            self.version += 1
            self._cv.notify_all()

    # ------------------------------------------------------------- resolve
    @staticmethod
    def output_folder(engine=None) -> Path:
        if engine is not None:
            f = engine.state.setting("output_folder", "")
            if f:
                p = Path(f)
                p.mkdir(parents=True, exist_ok=True)
                return p
        return default_output_dir()

    def resolve_effects(self, effects: list[dict], media_kind: str) -> tuple[list[str], dict, list[str]]:
        """Return (applied ids, params by id, skipped ids) honouring order-based conflicts."""
        applied: list[str] = []
        params: dict[str, dict] = {}
        skipped: list[str] = []
        for e in effects:
            eid = e["effectId"]
            spec = catalog.BY_ID[eid]
            if not spec.file_supported:
                skipped.append(eid)
                continue
            if media_kind == "audio" and spec.media == "video":
                skipped.append(eid)
                continue
            if any(c in applied for c in catalog.conflicts_of(eid)):
                skipped.append(eid)
                continue
            applied.append(eid)
            p = spec.defaults()
            p.update(catalog.validate_params(eid, e.get("params") or {}))
            params[eid] = p
        return applied, params, skipped

    STRICT_MESSAGE = ("NVIDIA only mode: file processing uses OpenBroadcast's own models, so it does not run "
                      "in this mode. Choose NVIDIA preferred or Open models only in Settings to process files.")

    def _refuse_in_strict(self) -> None:
        from ..core import modes
        if self.engine is not None and modes.mode(self.engine.state.settings()) == modes.NVIDIA_ONLY:
            raise FileError(-33004, self.STRICT_MESSAGE)

    def submit(self, input_path: str, effects: list[dict], batch_id: Optional[str] = None,
               output_folder: Optional[str] = None, output_path: Optional[str] = None) -> Job:
        self._refuse_in_strict()
        _local_path(input_path, "inputPath")
        for name, value in (("outputFolder", output_folder), ("outputPath", output_path)):
            if value:
                _local_path(value, name)
        p = Path(input_path)
        if not p.is_file():
            raise FileError(-33002, f"Input file not found: {input_path}", {"inputPath": input_path})
        ext = p.suffix.lower()
        if ext not in SUPPORTED_EXT:
            raise FileError(-33001, f"Unsupported file extension {ext}. Supported formats are "
                                    f"{', '.join(sorted(SUPPORTED_EXT))}.")
        if not effects or len(effects) > 32 or len({e.get('effectId') for e in effects}) != len(effects):
            raise FileError(-32602, "effects requires 1-32 unique effect ids")
        for e in effects:
            if e.get("effectId") not in catalog.BY_ID:
                raise FileError(-32602, f"Unknown effectId {e.get('effectId')}")
            if not catalog.BY_ID[e["effectId"]].file_supported:
                continue
        try:
            info = probe(str(p))
        except Exception as e:  # noqa: BLE001
            raise FileError(-33001, f"Unsupported or unreadable media file: {e}")
        applied, params, skipped = self.resolve_effects(effects, info.kind)
        if not applied:
            raise FileError(-33003, "None of the requested effects can be applied to this file",
                            {"skippedEffects": skipped})
        if "background_replace" in params:
            bg = params["background_replace"].get("imagePath")
            if not bg or not os.path.isfile(bg):
                raise FileError(-32602, "background_replace.imagePath must be an existing local file",
                                {"imagePath": bg})
        if output_path:
            out = Path(output_path)
            if out.suffix.lower() not in SUPPORTED_EXT:
                raise FileError(-33001, f"outputPath must end with a media extension "
                                        f"({', '.join(sorted(SUPPORTED_EXT))})")
        else:
            folder = Path(output_folder) if output_folder else self.output_folder(self.engine)
            folder.mkdir(parents=True, exist_ok=True)
            out_ext = ext
            if info.kind == "audio":
                out_ext = ".wav" if ext == ".wav" else ".m4a"
            elif ext not in (".mp4", ".mov", ".mkv"):
                out_ext = ".mp4"
            out = folder / f"{p.stem}_{datetime.now():%Y-%m-%d_%H_%M_%S}{out_ext}"
        if out.resolve() == p.resolve():
            raise FileError(-33001, "outputPath must not refer to the input file")
        if out.exists():
            raise FileError(-33001, f"A file with that name already exists: {out}", {"reason": "output_exists"})
        if len(str(out)) > 259 and sys.platform == "win32":
            raise FileError(-33001, "outputPath exceeds the path length limit")
        with self._lock:
            if batch_id and not any(j.batchId == batch_id for j in self.jobs.values()):
                batch_id = batch_id  # accept caller-provided ids for new batches too
            job = Job(id=_job_id("file-job"), batchId=batch_id or _job_id("file-batch"), sourcePath=str(p),
                      outputPath=str(out), mediaKind=info.kind, effects=applied, params=params,
                      skippedEffects=skipped)
            self.jobs[job.id] = job
            self.order.append(job.id)
        self._bump()
        self._emit("files:job", job.public())
        return job

    # ---------------------------------------------------------------- query
    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def list(self, status: Optional[str] = None, limit: int = 50, offset: int = 0) -> tuple[list[Job], int]:
        with self._lock:
            jobs = [self.jobs[i] for i in reversed(self.order)]
        if status:
            jobs = [j for j in jobs if j.status == status]
        return jobs[offset:offset + limit], len(jobs)

    def batch(self, batch_id: str) -> list[Job]:
        with self._lock:
            return [self.jobs[i] for i in self.order if self.jobs[i].batchId == batch_id]

    @staticmethod
    def batch_status(jobs: list[Job], paused: bool) -> str:
        st = {j.status for j in jobs}
        if not jobs:
            return "completed"
        if st <= TERMINAL:
            if len(st) == 1:
                return st.pop()
            return "mixed"
        if paused:
            return "paused_by_user"
        if "in_progress" in st:
            return "in_progress"
        return "queued" if st <= {"queued"} else "in_progress"

    def wait_for_update(self, cursor: Optional[int], timeout: float) -> int:
        with self._cv:
            if cursor is None:
                return self.version
            self._cv.wait_for(lambda: self.version != cursor or self._shutdown, timeout)
            return self.version

    # -------------------------------------------------------------- control
    def pause(self) -> str:
        with self._lock:
            if self.paused:
                return "no_change"
            self.paused = True
            cur = self._current
        if cur is not None:
            self._abort.set()
        self._bump()
        self._emit("files:paused", True)
        self._restore_live()
        return "queue_paused"

    def resume(self) -> str:
        with self._lock:
            if not self.paused:
                return "no_change"
            self.paused = False
            self._cv.notify_all()
        self._bump()
        self._emit("files:paused", False)
        return "queue_resumed"

    def cancel(self, job_ids: Optional[list[str]] = None, all_jobs: bool = False) -> list[Job]:
        affected = []
        with self._lock:
            targets = [self.jobs[i] for i in self.order] if all_jobs else [self.jobs[i] for i in (job_ids or [])
                                                                          if i in self.jobs]
            for j in targets:
                if j.status in ("queued", "in_progress"):
                    if j is self._current:
                        self._abort.set()
                    j.status = "cancelled"
                    j.reason = "cancelled_by_user"
                    j.recovery = "retry"
                    affected.append(j)
        if affected:
            self._bump()
            for j in affected:
                self._emit("files:job", j.public())
        return affected

    def retry(self, job_ids: Optional[list[str]] = None, all_jobs: bool = False) -> list[Job]:
        affected = []
        with self._lock:
            if all_jobs:
                targets = [self.jobs[i] for i in self.order if self.jobs[i].status == "failed"
                           and self.jobs[i].recovery == "retry"]
            else:
                targets = [self.jobs[i] for i in (job_ids or []) if i in self.jobs]
                targets = [j for j in targets if (j.status == "failed" and j.recovery == "retry")
                           or j.status == "cancelled"]
            for j in targets:
                j.status = "queued"
                j.progress = 0.0
                j.errorMessage = ""
                j.reason = ""
                j.recovery = ""
                affected.append(j)
            self._cv.notify_all()
        if affected:
            self._bump()
        return affected

    def remove(self, job_ids: list[str]) -> None:
        with self._lock:
            for i in job_ids:
                j = self.jobs.get(i)
                if j and j.status != "in_progress":
                    self.jobs.pop(i)
                    self.order.remove(i)
        self._bump()

    def shutdown(self) -> None:
        self._shutdown = True
        self._abort.set()
        with self._cv:
            self._cv.notify_all()

    # --------------------------------------------------------------- worker
    def _next(self) -> Optional[Job]:
        for i in self.order:
            j = self.jobs[i]
            if j.status == "queued":
                return j
        return None

    def _suspend_live(self) -> None:
        if self.engine is None or not self.engine.state.setting("pause_live_during_files", False):
            return
        st = self.engine.state
        if not st.has_live_snapshot():
            st.suspend_live()
            for s in catalog.SECTIONS:
                st.set_section_enabled(s, False)
            self.engine.notify(tr("File processing started. Audio/video effects paused."), "info",
                               "filePage.processing.startedWithLiveEffectsStopped")

    def _restore_live(self) -> None:
        if self.engine is not None and self.engine.state.has_live_snapshot():
            self.engine.state.restore_live()
            self.engine.notify(tr("File processing completed. Audio/video effects resumed."), "info", "LIVE_RESUMED")

    def _run(self) -> None:
        while not self._shutdown:
            with self._cv:
                job = None if self.paused else self._next()
                if job is None:
                    self._cv.wait(0.5)
                    if not self.paused and self._next() is None and self._current is None:
                        pass
                    continue
                job.status = "in_progress"
                job.progress = 0.0
                job.startedAt = time.time()
                self._current = job
                self._abort.clear()
            self._bump()
            self._emit("files:job", job.public())
            self._suspend_live()
            try:
                self._refuse_in_strict()               # the mode may have changed since it was queued
                self._process(job)
                job.status = "completed"
                job.progress = 1.0
            except Cancelled:
                if job.status != "cancelled":  # paused -> requeue, restarts on resume
                    job.status = "queued"
                    job.progress = 0.0
                self._cleanup_partial(job)
            except Exception as e:  # noqa: BLE001
                log.exception("file job failed")
                job.status = "failed"
                job.errorMessage = str(e) or "Processing failed due to an internal error. Please try again."
                job.recovery = "retry"
                self._cleanup_partial(job)
            finally:
                job.finishedAt = time.time()
                with self._lock:
                    self._current = None
            self._bump()
            self._emit("files:job", job.public())
            with self._lock:
                idle = self._next() is None
            if idle:
                self._restore_live()

    def _cleanup_partial(self, job: Job) -> None:
        if job.owns_output:
            try:
                os.unlink(job.outputPath)
            except OSError:
                pass
            job.owns_output = False

    def _progress(self, job: Job, value: float) -> None:
        if self._abort.is_set():
            raise Cancelled()
        job.progress = float(min(max(value, 0.0), 0.999))
        self._emit("files:progress", {"id": job.id, "progress": job.progress})

    # ---------------------------------------------------------- processing
    @staticmethod
    def _ensure_models(effects: list[str]) -> None:
        from ..core import models
        need = set()
        for e in effects:
            if e in ("noise_removal", "studio_voice"):
                need |= {"dfn3_enc", "dfn3_erb_dec", "dfn3_df_dec"}
            if e in ("background_blur", "background_replace", "background_remove", "virtual_key_light"):
                need |= {"modnet"}          # RVM only if the user downloaded it (optional, GPL-3.0)
            if e in ("auto_frame", "eye_contact", "vignette", "virtual_key_light"):
                need |= {"yunet"}
            if e == "eye_contact":
                need |= {"face_landmarks"}
            if e == "video_super_resolution":
                need |= {"realesr_x4v3"}
        for k in sorted(need):
            models.ensure(k)

    def _process(self, job: Job) -> None:
        info = probe(job.sourcePath)
        self._ensure_models(job.effects)
        audio_fx = {e: job.params[e] for e in job.effects if catalog.BY_ID[e].media == "audio"}
        video_fx = {e: job.params[e] for e in job.effects if catalog.BY_ID[e].media == "video"}
        with tempfile.TemporaryDirectory(prefix="obfile_") as tmp:
            processed_audio = None
            if info.has_audio and audio_fx:
                weight = 0.2 if info.kind == "video" and video_fx else 1.0
                processed_audio = os.path.join(tmp, "audio.wav")
                self._process_audio(job, info, audio_fx, processed_audio, 0.0, weight)
            if info.kind == "audio":
                self._encode_audio(job, processed_audio or job.sourcePath)
                return
            start = 0.2 if processed_audio and video_fx else 0.0
            self._process_video(job, info, video_fx, processed_audio, start)

    def _process_audio(self, job: Job, info: MediaInfo, fx: dict, dst: str, p0: float, span: float) -> None:
        import soundfile as sf
        from ..audio.effects import process_offline
        cmd = [ffmpeg_exe(), "-v", "error", "-i", job.sourcePath, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le",
               "-"]
        r = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError("Failed to decode the input file. It may be corrupt or in an unsupported format.")
        audio = np.frombuffer(r.stdout, np.float32)
        out = process_offline(audio, fx, catalog.MICROPHONE,
                              progress=lambda f: self._progress(job, p0 + span * f))
        sf.write(dst, out, 48000, subtype="PCM_16" if not dst.endswith(".wav") else "FLOAT")

    def _encode_audio(self, job: Job, src: str) -> None:
        job.owns_output = True
        out = job.outputPath
        codec = ["-c:a", "pcm_s16le"] if out.lower().endswith(".wav") else ["-c:a", "aac", "-b:a", "192k"]
        cmd = [ffmpeg_exe(), "-v", "error", "-y", "-i", src, *codec, out]
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError(f"Encoding the output failed. Please try again. {r.stderr[-300:]}")

    def _process_video(self, job: Job, info: MediaInfo, fx: dict, processed_audio: Optional[str], p0: float):
        from ..video.effects import FrameInterpolator
        from ..video.pipeline import EffectRunner
        w, h = info.width, info.height
        runner = EffectRunner(realtime=False)
        runner.update({k: v for k, v in fx.items()})
        ow, oh = runner.output_size(w, h)
        fg = fx.get("video_frame_generation")
        mult = int(fg.get("multiplier", 2)) if fg else 1
        interp = FrameInterpolator(str(fg.get("model", "balanced"))) if fg else None
        out_fps = info.fps * mult
        dec = subprocess.Popen([ffmpeg_exe(), "-v", "error", "-i", job.sourcePath, "-f", "rawvideo", "-pix_fmt",
                                "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               creationflags=_NO_WINDOW)
        enc_cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
                   "-r", f"{out_fps:.6f}", "-i", "-"]
        if processed_audio:
            enc_cmd += ["-i", processed_audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"]
        elif info.has_audio:
            enc_cmd += ["-i", job.sourcePath, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        br = int((self.engine.state.setting("file_output", {}) or {}).get("video_bitrate_kbps", 0)) if self.engine else 0
        vcodec = ["-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p"]
        vcodec += ["-b:v", f"{br}k"] if br else ["-crf", "18"]
        enc_cmd += [*vcodec, "-shortest", "-movflags", "+faststart", job.outputPath]
        job.owns_output = True
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        frame_bytes = w * h * 3
        total = max(info.frames, 1)
        prev = None
        n = 0
        try:
            while True:
                buf = dec.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                out, _ = runner.process(frame)
                if out.shape[1] != ow or out.shape[0] != oh:
                    import cv2
                    out = cv2.resize(out, (ow, oh))
                if interp is not None and prev is not None:
                    for mid in interp.interpolate(prev, out, [j / mult for j in range(1, mult)]):
                        enc.stdin.write(mid.tobytes())
                elif interp is not None and prev is None:
                    for _ in range(mult - 1):
                        enc.stdin.write(out.tobytes())
                enc.stdin.write(np.ascontiguousarray(out).tobytes())
                prev = out
                n += 1
                if n % 5 == 0:
                    self._progress(job, p0 + (1 - p0) * n / total)
        except Cancelled:
            dec.kill()
            enc.kill()
            raise
        finally:
            try:
                dec.stdout.close()
            except Exception:  # noqa: BLE001
                pass
            dec.wait()
        enc.stdin.close()
        err = enc.stderr.read().decode(errors="ignore")
        if enc.wait() != 0:
            raise RuntimeError(f"Encoding the output failed. Please try again. {err[-300:]}")
        if n == 0:
            raise RuntimeError("Failed to decode the input file. It may be corrupt or in an unsupported format.")
