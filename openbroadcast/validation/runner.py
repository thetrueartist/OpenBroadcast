"""The hardware test the installed application runs on the user's GPU.

Stages, each recorded in <run>/state.json as soon as it finishes, so a run that is interrupted
(or crashes the GPU driver) resumes after the last finished stage:

  environment   this computer, GPU and driver, the bundled ZLUDA and translator, the runtimes
  gpu           the NVIDIA worker starts (under ZLUDA on AMD) and the CUDA driver it sees answers
  translator    the translator's kernel corpus, translated and run on the GPU, against expected outputs
  inference     each of NVIDIA's models that is installed, through the worker: audio scored against a
                clean reference, video and AR checked for well-formed output; latency of each call
  combined      NVIDIA only mode through the app's own pipelines: the combined noise+echo model and a
                chained video effect pair, with the engine each effect reports
  performance   how fast NVIDIA's effects run as the application uses them, at 720p and 1080p, in a
                worker that records nothing: the checks above run with every launch waited for when
                CUDA calls are recorded, which makes them several times slower than real use
  matrix        NVIDIA's models with RDNA4's matrix instructions for their int8 multiplies (the
                setting "RDNA4 matrix instructions", ZLUDA_WMMA) and without: the same output byte
                for byte, and how long a call takes each way
  report        report.md and results.json, and an export with personal details removed

GPU utilisation and VRAM are sampled during the GPU stages (Windows performance counters). Nothing
here is simulated: a stage that cannot run says why and is not counted as passed. The test stand-ins
the unit tests use (OPENBROADCAST_WORKER_FAKE, the translator's --simulate) mark every result they
touch as not hardware evidence.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..branding import APP_NAME, APP_VERSION
from ..core.log import get_logger
from ..core.paths import data_dir, logs_dir

log = get_logger("validation")

STAGES = ("environment", "gpu", "translator", "inference", "combined", "performance", "matrix", "report")
#: Kernels of the translator's test corpus whose expected output is wrong, for the translator build
#: (its commit) the corpus belongs to: {kernel: (how its difference reads, why the corpus is wrong)}.
#: A kernel is put down to the corpus only when it differs in exactly that way; anything else it
#: does is a failure like any other. An entry goes when the pinned build has the corrected corpus.
CORPUS_ERRATA = {
    "ba218da0ace8": {
        "directed_conversions": (
            r"l: 6/3072 elements differ, first at \[11\]: np\.uint32\(0\) vs np\.uint32\(2147483648\)",
            "the corpus expects 0 for a NaN converted to a 64-bit integer; NVIDIA's PTX reference gives the top "
            "bit alone, which is what the GPU returned"),
        "sin_after_division": (
            r"out: max relative error [1-9]\.\d+e-0[5-9]$",
            "judged by a relative tolerance where its sum nearly cancels: one unit in the last place of the "
            "sine is 1e-5 of the output, and NVIDIA documents a larger error for its own sine"),
        "atomic_return": (
            r"acc: 1/64 elements differ, first at \[1\]: ",
            "every thread writes its own value to one cell and the corpus expects the last thread's; on a "
            "GPU any thread can be last"),
    },
}
CORPUS_ERRATA["ba218da0ace8"]["atomic_return@gshared"] = CORPUS_ERRATA["ba218da0ace8"]["atomic_return"]


def corpus_erratum(build: str, kernel: dict) -> Optional[str]:
    """Why this kernel's result is the corpus's doing and not the GPU's, or None."""
    import re
    known = CORPUS_ERRATA.get((build or "")[:12], {}).get(kernel.get("name", ""))
    if (known and kernel.get("status") == "WRONG_RESULT"
            and re.match(known[0], str(kernel.get("detail", "")))):
        return known[1]
    return None


Log = Callable[[str], None]
#: calls of each video and AR check (the first loads the model and is timed apart), and how much of
#: the reference recording the audio checks process (None: all of it). The offline runs of this test
#: on a CPU (compat/mockcuda) lower both.
FRAME_CALLS = 10
AUDIO_SECONDS: Optional[float] = None
#: frames timed for each case of the performance stage, and the frame sizes
PERFORMANCE_FRAMES = 60
PERFORMANCE_SIZES = ((1280, 720), (1920, 1080))
#: settings of the diagnostic run that slow every launch down: not for stages that measure speed
_DIAGNOSTIC_ENV = ("ZLUDA_CHECK_LAUNCHES", "ZLUDA_LOG_DIR")
#: frames each model runs with ZLUDA's launch profile on (every launch waited for alone, to see which
#: kernels a frame's time goes to), and how long the test waits for the profile's line, which ZLUDA
#: writes at most once a second
PROFILE_FRAMES = 20
PROFILE_SETTLE = 1.2
_PROFILE_ENV = "ZLUDA_PROFILE_LAUNCHES"
#: how long a model runs before its calls are timed: a GPU lowers its clocks while a model loads.
#: Timed without that, one code measured 1.8 times apart (SuperRes in the matrix stage, RX 9070 XT,
#: 1.1.27); how much of it the clocks were is not known.
WARM_SECONDS = 1.0
#: RDNA4's matrix instructions for NVIDIA's int8 multiplies (ZLUDA patches 0014 and 0015): the calls
#: of each case the matrix stage times in a pass, and how many times it times each way, in turns
_MATRIX_ENV = "ZLUDA_WMMA"
MATRIX_CALLS = 20
MATRIX_ROUNDS = 2
#: the models with none of those multiplies: they run the same code both ways, and how far apart the
#: two measure is how far the stage's figures can be trusted
MATRIX_CONTROLS = ("superres", "audio_noise_removal")
#: how long a block of audio is asked for again while NVIDIA's runtime says it is loading or busy
#: (_answered). The offline runs on a CPU (compat/mockcuda) raise it: a block takes minutes there.
ANSWER_PATIENCE = 30.0
#: the seconds of audio the matrix stage compares (the offline runs on a CPU take less)
MATRIX_AUDIO_SECONDS = 3.0
_PROFILE_LOG = "ZLUDA_SASS_TRANSLATOR_LOG"


#: no console window for the tools the test runs (the translator, ZLUDA): their output is captured
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def trace_dir() -> Path:
    """Where ZLUDA's trace goes when the test records CUDA calls (outside the run, so the raw trace,
    which holds NVIDIA's GPU modules, is never exported; export() adds a summary)."""
    return runs_dir() / "zluda-trace"


def trace_source(root: Path) -> Optional[Path]:
    """The folder the run's trace is in: the one the test asked for, or, if ZLUDA's launcher used its
    own default instead (%TEMP%\\zluda), that one when it was written after the run started."""
    if trace_dir().is_dir() and any(trace_dir().iterdir()):
        return trace_dir()
    import tempfile
    alt = Path(tempfile.gettempdir()) / "zluda"
    started = (root / "state.json").stat().st_mtime - 6 * 3600 if (root / "state.json").is_file() else 0
    if (root / "state.json").is_file() and alt.is_dir() and any(
            p.stat().st_mtime >= started for p in alt.iterdir()):
        return alt
    return None


def runs_dir() -> Path:
    return data_dir() / "hardware-test"


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs), q)) if xs else 0.0


def _timings(ms: list[float]) -> dict:
    return {"calls": len(ms), "p50_ms": round(_pct(ms, 50), 3), "p99_ms": round(_pct(ms, 99), 3),
            "max_ms": round(max(ms), 3) if ms else 0.0}


class Run:
    def __init__(self, root: Path, settings: dict, log: Log = print, launch=None, translator_cmd=None):
        """`launch` (a worker LaunchSpec factory) and `translator_cmd` (the translator's command
        prefix) default to the installed application's; tests replace them."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.log = log
        self._launch = launch
        self._translator_cmd = translator_cmd
        #: the commit of the translator build whose corpus the translator stage runs (its BUILD.json)
        self.translator_build = ""
        self.state_path = self.root / "state.json"
        self.state = self._load()
        self.client = None
        from ..nvidia.worker.client import WorkerClient
        #: how many worker processes had been started before this run: the application's own. Every
        #: one started after is the test's, in whichever stage it was started (a place in the list,
        #: so that a process id Windows hands out a second time still counts as the test's)
        self._started_before = len(WorkerClient.started_log)

    # -- state -------------------------------------------------------------------------------------
    def _load(self) -> dict:
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(st, dict) and isinstance(st.get("stages"), dict):
                if st.get("app") == f"{APP_NAME} {APP_VERSION}":
                    return st
                # results of another version say nothing about this one: they are kept aside, and
                # the run starts again (1.1.7 "continued" a 1.1.6 run and re-made its report)
                self.log(f"earlier results are from {st.get('app')}: starting again")
                old = self.root.with_name(f"{self.root.name}-{str(st.get('app', 'earlier')).split()[-1]}")
                shutil.rmtree(old, ignore_errors=True)
                self.root.rename(old)
                self.root.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError):
            pass
        return {"app": f"{APP_NAME} {APP_VERSION}", "started": dt.datetime.now().isoformat(timespec="seconds"),
                "stages": {}}

    def _save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def done(self, stage: str) -> bool:
        return stage in self.state["stages"]

    def rerun(self, stage: str) -> None:
        self.state["stages"].pop(stage, None)
        self._save()

    # -- running -----------------------------------------------------------------------------------
    def run(self, stages=STAGES, cancelled: Callable[[], bool] = lambda: False) -> dict:
        try:
            for st in stages:
                if cancelled():
                    break
                if self.done(st) and st != "report":
                    self.log(f"{st}: done in an earlier run ({self.state['stages'][st]['status']})")
                    continue
                self.log(f"{st}: running")
                t0 = time.monotonic()
                try:
                    res = getattr(self, f"_stage_{st}")()
                except Exception as e:  # noqa: BLE001
                    res = {"status": "error", "summary": f"{type(e).__name__}: {e}"}
                res["seconds"] = round(time.monotonic() - t0, 1)
                self.state["stages"][st] = res
                self._save()
                self.log(f"{st}: {res['status']} - {res.get('summary', '')}")
        finally:
            if self.client is not None:
                self.client.stop()
                self.client = None
            if (self.root / "report.md").is_file():
                (self.root / "results.json").write_text(json.dumps(self.state, indent=1, default=str),
                                                         encoding="utf-8")
        return self.state

    # -- stages ------------------------------------------------------------------------------------
    def _stage_environment(self) -> dict:
        from ..nvidia import runtime_env
        from ..setup import components
        rep = components.report(self.settings).to_dict()
        tr = runtime_env.translator_exe()
        version = ""
        if tr.is_file():
            r = subprocess.run([str(tr), "version"], capture_output=True, text=True, timeout=60,
                               creationflags=_NO_WINDOW)
            version = (r.stdout or r.stderr).strip()[-200:]
        stamp = runtime_env.zluda_dir() / "_build.txt"
        env = {"os": platform.platform(), "python": platform.python_version(), "report": rep,
               "translator_version": version,
               "zluda_build": stamp.read_text(encoding="utf-8")[:2000] if stamp.is_file() else ""}
        ok = rep["path"] != "unsupported" and any(rep["runtimes"].values())
        return {"status": "pass" if ok else "fail",
                "summary": f"{(rep.get('gpu') or {}).get('name', 'no GPU')}, path {rep['path']}"
                           + ("" if ok else f"; {'; '.join(rep['problems'])}"),
                "details": env}

    def _worker(self):
        from ..nvidia import runtime_env
        from ..nvidia.worker.client import WorkerClient
        if self.client is None or not self.client.alive():
            spec = self._launch() if self._launch else runtime_env.launch_spec(self.settings)
            self.client = WorkerClient(spec, self.root / "worker.log")
            self.client.start(timeout=300)
        return self.client

    def _fresh_worker(self):
        """A new worker for one model check: a crash, or a failed load that leaves NVIDIA's runtime in
        a bad state, then affects only that check (in 1.1.6 one crash failed every check after it)."""
        if self.client is not None:
            self.client.stop()
            self.client = None
        return self._worker()

    def _stage_gpu(self) -> dict:
        c = self._worker()
        cuda = c.hello.get("cuda") or {}
        fake = bool(c.hello.get("fake"))
        ok = not fake and bool(cuda.get("name")) and not cuda.get("error")
        return {"status": "pass" if ok else ("not_hardware" if fake else "fail"),
                "summary": (f"{cuda.get('name')} ({cuda.get('memory_mb')} MB, compute capability "
                            f"{cuda.get('compute_capability')}) via {c.launch.via}") if cuda.get("name")
                else f"the CUDA driver did not answer: {cuda.get('error', 'no device')}",
                "details": {"hello": c.hello, "via": c.launch.via}}

    def _stage_translator(self) -> dict:
        from ..nvidia import runtime_env
        out = self.root / "translator"
        if self._translator_cmd is not None:
            cmd = list(self._translator_cmd)
        else:
            # the bundled executable (installed app), or, in a checkout, the pinned build unpacked
            exe = runtime_env.translator_exe()
            if not exe.is_file() and not getattr(sys, "frozen", False) and sys.platform == "win32":
                sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "compat"))
                import translator as pinned
                exe = pinned.executable()
            if not exe.is_file():
                return {"status": "skipped", "summary": f"no translator executable at {exe}"}
            corpus = exe.parent / "_internal" / "sasslift" / "corpus.zip"
            cmd = [str(exe), "hw-validate", "--corpus", str(corpus)]
            try:
                self.translator_build = str(json.loads((exe.parent / "BUILD.json").read_text(encoding="utf-8"))
                                            .get("commit", ""))
            except (OSError, ValueError):
                self.translator_build = ""
        spec = self._launch() if self._launch else runtime_env.launch_spec(self.settings)
        # Without the launch checking of a recorded run: it waits for the GPU after every launch,
        # which took 170 to 210 ms a launch on an RX 9070 XT and made this stage last over an hour
        # (200 timed launches for each of 103 kernels). Each kernel runs in a process of its own
        # and is named in the results, so a fault is put down to its kernel without it.
        env = {k: v for k, v in {**os.environ, **spec.env}.items() if k not in _DIAGNOSTIC_ENV}
        if spec.via == "zluda":
            # and each kernel that uses shared memory once more as the variant ZLUDA launches when
            # a kernel asks for more shared memory than the GPU has: NVIDIA's larger models depend
            # on those, and here the right answers are known
            cmd += ["--zluda", str(runtime_env.zluda_dir()), "--shared-in-global"]
        cmd += ["--out", str(out)]
        with open(self.root / "translator.log", "w", encoding="utf-8", errors="replace") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=6 * 3600,
                                creationflags=_NO_WINDOW).returncode
        res = out / "results.json"
        if not res.is_file():
            return {"status": "error", "summary": f"the translator's hardware test wrote no results (exit {rc})"}
        data = json.loads(res.read_text(encoding="utf-8"))
        kernels = data.get("kernels") or []
        counts: dict = {}
        for k in kernels:
            counts[k.get("status", "?")] = counts.get(k.get("status", "?"), 0) + 1
        good = sum(v for s, v in counts.items() if s in ("ok", "ok_within_tolerance"))
        simulated = bool(data.get("simulated"))
        failures = [k for k in kernels if k.get("status") not in ("ok", "ok_within_tolerance")]
        # a kernel whose expected output is known to be wrong in this build's corpus, and that
        # differs in exactly that way, says nothing against the GPU: it is named with the reason
        corpus_errors = []
        for k in failures:
            why = corpus_erratum(self.translator_build, k)
            if why:
                corpus_errors.append({"name": k.get("name"), "detail": k.get("detail"), "why": why})
        named = {e["name"] for e in corpus_errors}
        failures = [k for k in failures if k.get("name") not in named]
        if not kernels:
            status = "fail"
        elif simulated:
            status = "not_hardware"
        else:
            status = "pass" if not failures else "fail"
        variants = [k for k in kernels if k.get("shared_in_global")]
        variants_ok = sum(1 for k in variants if k.get("status") in ("ok", "ok_within_tolerance"))
        return {"status": status, "summary": f"{good}/{len(kernels)} kernels as expected {counts}"
                + (f"; {len(corpus_errors)} of the others are errors of the test itself, not of the GPU "
                   f"({', '.join(sorted(named))}: see the report)" if corpus_errors else "")
                + (f"; with shared memory in global memory: {variants_ok}/{len(variants)}" if variants else "")
                + (" (SIMULATED: not hardware evidence)" if simulated else ""),
                "details": {"device": data.get("device"), "counts": counts, "simulated": simulated,
                            "shared_in_global": {"run": len(variants), "as_expected": variants_ok},
                            "failures": failures[:40], "corpus_errors": corpus_errors}}

    def _sampled(self, name: str, fn):
        from ..nvidia.worker.client import WorkerClient
        from .gpu_monitor import GpuSampler
        with GpuSampler(self.root / "gpu" / f"{name}.csv") as s:
            res = fn()
        # the test's own workers are not "other programs", and one of them is used by several
        # stages: 1.1.25's report named the worker the stage before had started
        res.setdefault("details", {})["gpu"] = s.summary(own_pids=set(WorkerClient.started_log[self._started_before:]))
        return res

    def _stage_inference(self) -> dict:
        return self._sampled("inference", self._inference)

    def _inference(self) -> dict:
        from ..nvidia import afx_runtime_dir, ar_runtime_dir, vfx_runtime_dir
        from ..nvidia.worker.client import ARProxy, AudioProxy, VideoProxy, WorkerError
        from . import quality as q
        c = self._worker()
        fake = bool(c.hello.get("fake"))
        s = self.settings
        rts = {"afx": afx_runtime_dir(s.get("nvidia_afx_dir") or None),
               "vfx": vfx_runtime_dir(s.get("nvidia_vfx_dir") or None),
               "ar": ar_runtime_dir(s.get("nvidia_ar_dir") or None)}
        results: dict = {}
        clean = q.read(q.CLEAN)
        if AUDIO_SECONDS:
            clean = clean[:int(48000 * AUDIO_SECONDS)]
        cases = {"noise_removal": q.mix(clean, "pink", 5.0, seed=1),
                 "room_echo_removal": _reverb(clean),
                 "noise_and_echo_removal": q.mix(_reverb(clean), "pink", 5.0, seed=2)}
        for eid, noisy in cases.items():
            if not rts["afx"]:
                results[eid] = {"status": "skipped", "why": "NVIDIA's Audio Effects runtime is not set up"}
                continue
            try:
                c = self._fresh_worker()
                p = AudioProxy(c, eid, str(rts["afx"]))
                p.configure({"strength": 1.0})
                out, ms = [], []
                for i in range(0, len(noisy) - 480 + 1, 480):
                    t = time.perf_counter()
                    out.append(p.process(noisy[i:i + 480]))
                    ms.append((time.perf_counter() - t) * 1000)
                p.close()
                y = np.concatenate(out)
                sc = q.score(clean[:len(y)], noisy[:len(y)], y)
                finite = bool(np.isfinite(y).all())
                improved = sc.get("si_sdr_improvement_db", 0) > 0
                (self.root / "audio").mkdir(parents=True, exist_ok=True)
                q.write(self.root / "audio" / f"{eid}.wav", y)
                results[eid] = {"status": "pass" if finite and improved and not fake else
                                ("not_hardware" if fake else "fail"),
                                "model": p.model_name, "score": sc, "finite": finite, "timing": _timings(ms)}
            except WorkerError as e:
                results[eid] = {"status": "fail", "why": str(e)}
        frame = _test_frame()
        if rts["vfx"]:
            try:
                c = self._fresh_worker()
                v = VideoProxy(c, str(rts["vfx"]))
                checks = {"matte": lambda: v.matte(frame), "denoise": lambda: v.denoise(frame, 1.0),
                          "blur": lambda: v.blur(frame, np.full(frame.shape[:2], 0.5, np.float32), 0.8),
                          "composite": lambda: v.composite(frame, np.full(frame.shape[:2], 0.5, np.float32),
                                                           np.zeros_like(frame)),
                          "remove": lambda: v.remove(frame, np.full(frame.shape[:2], 0.5, np.float32), (0, 255, 0))}
                for name, fn in checks.items():
                    try:        # one check that fails says nothing about the next (1.1.19: blur failed,
                        results[f"video_{name}"] = _frame_case(fn, frame, name, fake, self.root / "video")
                    except WorkerError as e:      # and compositing was never tried)
                        results[f"video_{name}"] = {"status": "fail", "why": str(e)}
                        if not c.alive():
                            raise
            except WorkerError as e:
                results["video"] = {"status": "fail", "why": str(e)}
        else:
            results["video"] = {"status": "skipped", "why": "NVIDIA's Video Effects runtime is not set up"}
        if rts["ar"]:
            try:
                c = self._fresh_worker()
                a = ARProxy(c, str(rts["ar"]))
                for name, fn, save in (("face_boxes", lambda: a.face_boxes(frame), None),
                                       ("eye_contact", lambda: a.eye_contact(frame), self.root / "video")):
                    try:
                        results[f"ar_{name}"] = _frame_case(fn, frame, name, fake, save)
                    except WorkerError as e:
                        results[f"ar_{name}"] = {"status": "fail", "why": str(e)}
                        if not c.alive():
                            raise
                if "boxes" in results.get("ar_face_boxes", {}):
                    results["ar_face_boxes"]["note"] = "the test frame has no face: no box is the right answer"
            except WorkerError as e:
                results["ar"] = {"status": "fail", "why": str(e)}
        else:
            results["ar"] = {"status": "skipped", "why": "NVIDIA's AR runtime is not set up"}
        ran = [r for r in results.values() if r["status"] != "skipped"]
        status = ("not_hardware" if fake else
                  "fail" if any(r["status"] == "fail" for r in ran) or not ran else "pass")
        n_ok = sum(r["status"] == "pass" for r in ran)
        return {"status": status, "summary": f"{n_ok}/{len(ran)} NVIDIA model checks passed"
                + (f", {len(results) - len(ran)} not set up" if len(ran) < len(results) else ""),
                "details": results}

    def _stage_combined(self) -> dict:
        return self._sampled("combined", self._combined)

    def _combined(self) -> dict:
        """NVIDIA only mode through the application's own audio chain and video runner, with the
        worker's proxies: what a user gets with those effects on."""
        from .. import nvidia
        from ..audio.effects import AudioChain
        from ..core import catalog, engines
        from ..nvidia import afx_runtime_dir, vfx_runtime_dir
        from ..nvidia.worker.client import AudioProxy, VideoProxy
        from ..video.pipeline import EffectRunner
        from . import quality as q
        c = self._worker()
        fake = bool(c.hello.get("fake"))
        afx = afx_runtime_dir(self.settings.get("nvidia_afx_dir") or None)
        vfx = vfx_runtime_dir(self.settings.get("nvidia_vfx_dir") or None)
        out: dict = {}
        nvidia.set_factories(audio=(lambda eid: AudioProxy(c, eid, str(afx))) if afx else None)
        try:
            if afx:
                chain = AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia", strict=True)
                chain.update({"noise_removal": {"strength": 1.0}, "room_echo_removal": {"strength": 1.0}})
                clean = q.read(q.CLEAN)[:int(48000 * min(5.0, AUDIO_SECONDS or 5.0))]
                noisy = q.mix(_reverb(clean), "pink", 5.0, seed=3)
                ms = []
                for i in range(0, len(noisy) - 480 + 1, 480):
                    t = time.perf_counter()
                    chain.process(noisy[i:i + 480])
                    ms.append((time.perf_counter() - t) * 1000)
                info = chain.backend_info()
                chain.reload()
                out["audio_noise_and_echo"] = {
                    "status": "pass" if all(v["engine"] == engines.NVIDIA for v in info.values()) and not fake
                    else ("not_hardware" if fake else "fail"),
                    "engines": info, "timing": _timings(ms), "realtime_budget_ms": 10.0}
            else:
                out["audio_noise_and_echo"] = {"status": "skipped", "why": "no Audio Effects runtime"}
            if vfx:
                runner = EffectRunner(realtime=True)
                runner.hub.nvidia_requested = runner.hub.strict = True
                proxy = runner.hub.maxine = VideoProxy(c, str(vfx))
                runner.update({"video_noise_removal": {"strength": 0.8}, "background_blur": {"strength": 0.8}})
                frame = _test_frame()
                ms = []
                for _ in range(3 * FRAME_CALLS):
                    t = time.perf_counter()
                    runner.process(frame.copy())
                    ms.append((time.perf_counter() - t) * 1000)
                info = runner.engine_info()
                try:        # the hub lets go of its engine when NVIDIA's runtime fails: close ours
                    proxy.close()
                except Exception:  # noqa: BLE001
                    pass
                out["video_denoise_and_blur"] = {
                    "status": "pass" if all(v["engine"] == engines.NVIDIA for v in info.values()) and not fake
                    else ("not_hardware" if fake else "fail"),
                    "engines": info, "timing": _timings(ms[1:]),
                    "fps": round(1000 / statistics.median(ms[1:]), 1) if len(ms) > 1 else 0.0}
            else:
                out["video_denoise_and_blur"] = {"status": "skipped", "why": "no Video Effects runtime"}
        finally:
            nvidia.set_factories()
        ran = [r for r in out.values() if r["status"] != "skipped"]
        status = ("not_hardware" if fake else "fail" if not ran or any(r["status"] != "pass" for r in ran)
                  else "pass")
        return {"status": status, "summary": ", ".join(f"{k}: {v['status']}" for k, v in out.items()),
                "details": out}

    def _stage_performance(self) -> dict:
        return self._sampled("performance", self._performance)

    def _quiet_spec(self):
        """How the application starts its worker in ordinary use: no call trace, no launch checking."""
        from ..nvidia import runtime_env
        if self._launch:
            spec = self._launch()
        else:
            spec = runtime_env.launch_spec({k: v for k, v in self.settings.items() if k != "zluda_trace"})
        spec.env = {k: v for k, v in spec.env.items() if k not in _DIAGNOSTIC_ENV}
        return spec

    def _quiet_worker(self):
        from ..nvidia.worker.client import WorkerClient
        if self.client is not None:
            self.client.stop()
            self.client = None
        self.client = WorkerClient(self._quiet_spec(), self.root / "worker.log")
        self.client.start(timeout=300)
        return self.client

    def _profiles(self, rts: dict, fake: bool) -> dict:
        """Which kernels a frame's GPU time goes to: each of NVIDIA's video and AR models a few
        frames, in a worker of its own with ZLUDA's launch profile on (every launch made alone and
        timed). The waiting makes the frames slow: how fast the application is, the cases before
        this say. Without ZLUDA (an NVIDIA GPU) no profile is written and the cases are not run."""
        from ..core import engines
        from ..nvidia.worker.client import ARProxy, VideoProxy, WorkerClient, WorkerError
        from ..video.pipeline import EffectRunner
        cases = {"background_blur": ("vfx", {"background_blur": {"strength": 0.7}}),
                 "noise_removal": ("vfx", {"video_noise_removal": {"strength": 0.8}}),
                 "eye_contact": ("ar", {"eye_contact": {}})}
        out: dict = {}
        w, h = PERFORMANCE_SIZES[0]
        frame = _test_frame(w, h)
        for name, (rt, enabled) in cases.items():
            if not rts[rt]:
                continue
            key = f"profile_{name}_{h}p"
            log = self.root / "profile" / f"{name}.jsonl"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.unlink(missing_ok=True)
            client = proxy = None

            def mark() -> int:
                time.sleep(PROFILE_SETTLE)        # the launch after this writes the profile's line
                return log.stat().st_size if log.is_file() else 0
            try:
                spec = self._quiet_spec()
                spec.env = {**spec.env, _PROFILE_ENV: "1", _PROFILE_LOG: str(log)}
                client = WorkerClient(spec, self.root / "worker.log")
                client.start(timeout=300)
                proxy = (VideoProxy if rt == "vfx" else ARProxy)(client, str(rts[rt]))
                runner = EffectRunner(realtime=True)
                runner.hub.nvidia_requested = runner.hub.strict = True
                runner.hub.maxine, runner.hub.maxine_ar = (proxy, None) if rt == "vfx" else (None, proxy)
                runner.update(enabled)
                for _ in range(2):                # loads the model, and a frame more
                    runner.process(frame.copy())
                at = mark()
                for _ in range(PROFILE_FRAMES):
                    runner.process(frame.copy())
                end = mark()
                runner.process(frame.copy())
                info = runner.engine_info()
                before, after = _profile_line(log, at), _profile_line(log, end)
                if any(v["engine"] != engines.NVIDIA for v in info.values()):
                    out[key] = {"status": "fail", "why": "; ".join(
                        f"{k}: {v.get('error') or v.get('fallback')}" for k, v in info.items()
                        if v["engine"] != engines.NVIDIA)}
                elif before is None or after is None:
                    out[key] = {"status": "skipped", "why": "no launch profile was written: it is ZLUDA's, "
                                "on AMD GPUs"}
                else:
                    out[key] = {"status": "not_hardware" if fake else "pass",
                                **_profile_per_frame(before, after, PROFILE_FRAMES)}
            except WorkerError as e:
                out[key] = {"status": "fail", "why": str(e)}
            finally:
                for closing in (getattr(proxy, "close", None), getattr(client, "stop", None)):
                    try:
                        if closing is not None:
                            closing()
                    except Exception:  # noqa: BLE001
                        pass
        return out

    def _performance(self) -> dict:
        """Frames a second of what a user switches on, through the application's own runner, and
        where the worker says each frame's time went. Loading is not timed: every case runs until
        its models are in before its frames are counted."""
        from ..core import engines
        from ..nvidia import afx_runtime_dir, ar_runtime_dir, vfx_runtime_dir
        from ..nvidia.worker.client import ARProxy, AudioProxy, Loading, VideoProxy, WorkerClient, WorkerError
        from ..video.pipeline import EffectRunner
        s = self.settings
        rts = {"afx": afx_runtime_dir(s.get("nvidia_afx_dir") or None),
               "vfx": vfx_runtime_dir(s.get("nvidia_vfx_dir") or None),
               "ar": ar_runtime_dir(s.get("nvidia_ar_dir") or None)}
        out: dict = {}
        c_ar = None
        try:
            c = self._quiet_worker()
            # As the application runs them: a worker process for each runtime (unless it is set to
            # one), so eye contact beside a video effect is two processes sharing the GPU.
            if rts["ar"] and rts["vfx"] and not s.get("nvidia_single_worker"):
                c_ar = WorkerClient(self._quiet_spec(), self.root / "worker-ar.log")
                c_ar.start(timeout=300)
        except WorkerError as e:
            if c_ar is not None:
                c_ar.stop()
            return {"status": "fail", "summary": str(e), "details": {}}
        fake = bool(c.hello.get("fake"))
        cases = {"background_blur": {"background_blur": {"strength": 0.7}},
                 "background_remove": {"background_remove": {"fillColor": "#00ff00"}},
                 "noise_removal": {"video_noise_removal": {"strength": 0.8}},
                 "noise_removal_and_blur": {"video_noise_removal": {"strength": 0.8},
                                            "background_blur": {"strength": 0.7}},
                 "eye_contact": {"eye_contact": {}},
                 "blur_and_eye_contact": {"background_blur": {"strength": 0.7}, "eye_contact": {}}}
        video = ar = None
        try:
            video = VideoProxy(c, str(rts["vfx"])) if rts["vfx"] else None
            ar = ARProxy(c_ar or c, str(rts["ar"])) if rts["ar"] else None
            for w, h in PERFORMANCE_SIZES:
                frame = _test_frame(w, h)
                # and NVIDIA's SuperRes to twice the size, which 1.1.20's test did not time
                doubled = {"super_resolution": {"video_super_resolution": {"outputHeight": 2 * h, "mode": "quality"}}}
                for name, enabled in {**cases, **doubled}.items():
                    needs_ar = "eye_contact" in enabled
                    needs_vfx = any(k != "eye_contact" for k in enabled)
                    key = f"{name}_{h}p"
                    if (needs_ar and ar is None) or (needs_vfx and video is None):
                        out[key] = {"status": "skipped", "why": "the runtime it needs is not set up"}
                        continue
                    try:
                        runner = EffectRunner(realtime=True)
                        runner.hub.nvidia_requested = runner.hub.strict = True
                        runner.hub.maxine, runner.hub.maxine_ar = video, ar
                        runner.update(enabled)
                        t = time.perf_counter()
                        runner.process(frame.copy())                # loads what the case needs
                        load_ms = (time.perf_counter() - t) * 1000
                        runner.process(frame.copy())
                        _settle(runner, frame)
                        _warm(lambda: runner.process(frame.copy()))
                        for p in (video, ar):
                            if p is not None:
                                p.stats()                          # count from here
                        ms = []
                        for _ in range(PERFORMANCE_FRAMES):
                            t = time.perf_counter()
                            runner.process(frame.copy())
                            ms.append((time.perf_counter() - t) * 1000)
                        info = runner.engine_info()
                        nvidia = all(v["engine"] == engines.NVIDIA for v in info.values())
                        where = {}
                        for label, p in (("video", video if needs_vfx else None), ("ar", ar if needs_ar else None)):
                            if p is not None:
                                where[label] = p.stats()
                        med = statistics.median(ms)
                        out[key] = {"status": "not_hardware" if fake else ("pass" if nvidia else "fail"),
                                    "fps": round(1000.0 / med, 1) if med > 0 else 0.0, "timing": _timings(ms),
                                    "first_frame_ms": round(load_ms, 1), "worker_ms_per_frame": where,
                                    "processes": len({id(p.ch.client) for p, used in ((video, needs_vfx), (ar, needs_ar))
                                                      if used}),
                                    "engines": {k: v["engine"] for k, v in info.items()},
                                    "ran": {k: v.get("detail", "") for k, v in info.items()},
                                    **({} if nvidia else {"why": "; ".join(
                                        f"{k}: {v.get('error') or v.get('fallback')}" for k, v in info.items()
                                        if v["engine"] != engines.NVIDIA)})}
                    except WorkerError as e:
                        out[key] = {"status": "fail", "why": str(e)}
                        if not c.alive() or (c_ar is not None and not c_ar.alive()):
                            raise
            if rts["afx"]:
                try:        # how long a 10 ms block of the combined model takes
                    p = AudioProxy(c, "noise_and_echo_removal", str(rts["afx"]))
                    x = (np.random.default_rng(3).standard_normal(480) * 0.05).astype(np.float32)
                    for _ in range(50):
                        _answered(lambda: p.process(x))            # its first blocks: not timed, waited for
                    ms, late = [], 0
                    for _ in range(500):
                        t = time.perf_counter()
                        try:
                            p.process(x)
                        except Loading:                            # given up as late: a block lost, live
                            late += 1
                            _answered(lambda: p.process(x))
                            continue
                        ms.append((time.perf_counter() - t) * 1000)
                    p.close()
                    worst = _pct(ms, 99)
                    ok = worst < 10.0 and not late
                    out["audio_noise_and_echo"] = {"status": "not_hardware" if fake else ("pass" if ok else "fail"),
                                                   "timing": _timings(ms), "realtime_budget_ms": 10.0,
                                                   **({"late_blocks": late, "why": f"{late} of 500 blocks were not "
                                                       "answered in time"} if late else {})}
                except WorkerError as e:
                    out["audio_noise_and_echo"] = {"status": "fail", "why": str(e)}
        except WorkerError as e:
            out["worker"] = {"status": "fail", "why": str(e)}
        finally:
            for p in (video, ar):
                if p is not None:
                    try:
                        p.close()
                    except Exception:  # noqa: BLE001
                        pass
            if c_ar is not None:
                c_ar.stop()
        if self.client is not None:              # the profile's workers are its own
            self.client.stop()
        out.update(self._profiles(rts, fake))
        ran = [r for r in out.values() if r["status"] != "skipped"]
        status = ("not_hardware" if fake else "fail" if not ran or any(r["status"] == "fail" for r in ran) else "pass")
        first = f"_{PERFORMANCE_SIZES[0][1]}p"
        fps = ", ".join(f"{k} {v['fps']:g} fps" for k, v in out.items() if "fps" in v and k.endswith(first))
        summary = fps or ", ".join(f"{k}: {v['status']}" for k, v in out.items())
        out["matrix_instructions"] = self._matrix_probe(fake)        # information: never the stage's result
        return {"status": status, "summary": summary, "details": out}

    #: how long the matrix probe's process may take (it launches a thousand tiny kernels: a second or two)
    MATRIX_PROBE_TIMEOUT = 120.0

    @staticmethod
    def _probe_command() -> list:
        """The matrix probe as a process of its own: the installed application's console
        executable, or this Python from a checkout."""
        if getattr(sys, "frozen", False):
            cli = Path(sys.executable).with_name("OpenBroadcastCLI.exe" if sys.platform == "win32" else "OpenBroadcastCLI")
            return [str(cli if cli.is_file() else sys.executable), "--matrix-probe"]
        return [sys.executable, "-m", "openbroadcast.validation.matrix_probe"]

    def _matrix_probe(self, fake: bool) -> dict:
        """What RDNA4's matrix instructions do with their registers (matrix_probe.py): what the
        next step for noise removal's and super resolution's speed needs to know, and AMD does not
        publish. With AMD's runtime alone, in a process of its own, after everything else of the
        stage; whatever happens to it is written down and changes no result."""
        from ..nvidia import runtime_env
        if fake:
            return {"status": "skipped", "summary": "the stand-in worker has no GPU"}
        hip = runtime_env.hip_dir(self.settings)
        if hip is None:
            return {"status": "skipped", "summary": "AMD's HIP runtime is not set up"}
        result = self.root / "matrix-probe.json"
        result.unlink(missing_ok=True)
        try:
            p = subprocess.run([*self._probe_command(), "--hip", str(hip), "--out", str(result)],
                               capture_output=True, timeout=self.MATRIX_PROBE_TIMEOUT,
                               creationflags=0x08000000 if sys.platform == "win32" else 0)
        except subprocess.TimeoutExpired:
            return {"status": "fail", "summary": f"the probe did not finish in {self.MATRIX_PROBE_TIMEOUT:g} s"}
        except OSError as e:
            return {"status": "fail", "summary": f"the probe did not start: {e}"}
        try:
            res = json.loads(result.read_text(encoding="utf-8"))
            if not isinstance(res, dict) or "status" not in res:
                raise ValueError("not a result")
            return res
        except (OSError, ValueError):
            tail = (p.stderr or p.stdout or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
            return {"status": "fail", "summary": f"the probe ended with exit code {p.returncode} and no result"
                    + (": " + " | ".join(tail) if tail else "")}

    def _stage_matrix(self) -> dict:
        return self._sampled("matrix", self._matrix)

    def _matrix(self) -> dict:
        """NVIDIA's models with RDNA4's matrix instructions for their int8 multiplies and without, each
        case the same input both ways: the output must be the same byte for byte (the multiplies are
        of integers, exact either way), and the time a call takes says what the instructions give. On
        a GPU that is not RDNA4 ZLUDA ignores the setting, and both ways run the same code.

        The first pass each way loads the models; with the instructions on, the first time, that
        compiles NVIDIA's int8 models again (minutes). It is not timed. Then the ways are timed in
        turns, each pass in a new worker with its models warm: 1.1.27 ran each way once, the second
        right after minutes of compiling, and measured SuperRes, whose code is the same both ways,
        1.8 times slower the second time. The models whose code is the same say how far apart two
        measurements of one thing were, and only a larger difference is called one."""
        from ..nvidia import afx_runtime_dir, ar_runtime_dir, vfx_runtime_dir
        from . import quality as q
        s = self.settings
        rts = {"afx": afx_runtime_dir(s.get("nvidia_afx_dir") or None),
               "vfx": vfx_runtime_dir(s.get("nvidia_vfx_dir") or None),
               "ar": ar_runtime_dir(s.get("nvidia_ar_dir") or None)}
        frame = _test_frame()
        large = _test_frame(*PERFORMANCE_SIZES[1])
        small = _test_frame(640, 360)
        clean = q.read(q.CLEAN)[:int(48000 * MATRIX_AUDIO_SECONDS)]
        noisy = q.mix(clean, "pink", 5.0, seed=1)
        cases = []
        if rts["vfx"]:
            cases += [("denoise_720p", "vfx", lambda p: p.denoise(frame, 1.0)),
                      (f"denoise_{large.shape[0]}p", "vfx", lambda p: p.denoise(large, 1.0)),
                      ("matte", "vfx", lambda p: p.matte(frame)),
                      ("superres", "vfx", lambda p: p.superres(small, 2.0, 1))]
        if rts["ar"]:
            cases += [("face_boxes", "ar", lambda p: p.face_boxes(frame)),
                      ("eye_contact", "ar", lambda p: p.eye_contact(frame))]
        if rts["afx"]:
            def audio(p):
                return np.concatenate([_answered(lambda i=i: p.process(noisy[i:i + 480]))
                                       for i in range(0, len(noisy) - 480 + 1, 480)])
            cases.append(("audio_noise_removal", "afx", audio))
        if not cases:
            return {"status": "skipped", "summary": "none of NVIDIA's runtimes is set up", "details": {}}
        if self.client is not None:
            self.client.stop()
            self.client = None
        ways = ("emulated", "matrix")
        runs: dict = {way: [] for way in ways}              # each way's passes, the one that loads first
        fake = False
        order = [(way, False) for way in ways]
        for i in range(MATRIX_ROUNDS):
            order += [(way, True) for way in (ways if i % 2 else ways[::-1])]
        for way, timed in order:
            out, is_fake = self._matrix_pass(way, timed, cases, rts)
            runs[way].append(out)
            fake = fake or is_fake
        details: dict = {}
        for name, _, _ in cases:
            passes = {way: [r.get(name, {"error": "did not run"}) for r in runs[way]] for way in ways}
            errors = {way: next((r["error"] for r in passes[way] if "error" in r), "") for way in ways}
            if any(errors.values()):
                details[name] = {"status": "fail", "why": "; ".join(f"{w}: {e}" for w, e in errors.items() if e)}
                continue
            # the first output with the others' first and the second with their second: noise removal,
            # the matte and the audio models carry something from one frame to the next
            def agree(some, other):
                return all(_same_output(some[k], other[k]) for k in ("out", "again"))
            same = all(agree(passes["emulated"][0], r) for way in ways for r in passes[way])
            steady = all(agree(passes[way][0], r) for way in ways for r in passes[way])
            details[name] = {"status": "not_hardware" if fake else ("pass" if same else "fail"),
                             "same_output": same, "repeatable": steady}
            for way in ways:
                ms = [r["p50_ms"] for r in passes[way] if r.get("p50_ms") is not None]
                details[name][way] = {"p50_ms": round(statistics.median(ms), 3), "passes_ms": ms,
                                      "first_ms": passes[way][0]["first_ms"]}
        apart = _matrix_speeds(details)["error"]
        ran = list(details.values())
        status = ("not_hardware" if fake else "fail" if any(r["status"] != "pass" for r in ran) else "pass")
        n_same = sum(1 for r in ran if r.get("same_output"))
        summary = f"{n_same}/{len(ran)} outputs the same byte for byte"
        said = []
        for speed in ("faster", "slower", "no clear difference"):
            which = [f"{k} {v['emulated']['p50_ms']:g} to {v['matrix']['p50_ms']:g} ms" for k, v in details.items()
                     if v.get("speed") == speed]
            if which:
                said.append(f"{speed}: " + ", ".join(which))
        if said:
            summary += "; with the matrix instructions " + "; ".join(said)
        if apart:
            summary += f" (the same code measured up to {apart:g}x apart)"
        return {"status": status, "summary": summary, "details": details, "same_code_apart": apart}

    def _matrix_pass(self, way: str, timed: bool, cases: list, rts: dict) -> tuple:
        """One worker, with the matrix instructions ("matrix") or without ("emulated"), and every case
        in it: ({case: its first output and its second, how long the first call took and, in a pass that
        is timed, the median of the calls after a second of them} or {case: error}, whether the worker
        is the tests' stand-in)."""
        from ..nvidia.worker.client import ARProxy, AudioProxy, VideoProxy, WorkerClient, WorkerError
        out: dict = {}
        fake = False
        client = None
        proxies: dict = {}
        try:
            spec = self._quiet_spec()
            spec.env = {k: v for k, v in spec.env.items() if k != _MATRIX_ENV}
            if way == "matrix":
                spec.env[_MATRIX_ENV] = "1"
            client = WorkerClient(spec, self.root / f"worker-{way}.log")
            client.start(timeout=300)
            fake = bool(client.hello.get("fake"))
            for name, rt, call in cases:
                try:
                    if rt not in proxies:
                        proxies[rt] = (VideoProxy(client, str(rts["vfx"])) if rt == "vfx" else
                                       ARProxy(client, str(rts["ar"])) if rt == "ar" else
                                       AudioProxy(client, "noise_removal", str(rts["afx"])))
                        if rt == "afx":
                            proxies[rt].configure({"strength": 1.0})
                    p = proxies[rt]
                    t = time.perf_counter()
                    first_out = call(p)
                    first = (time.perf_counter() - t) * 1000
                    t = time.perf_counter()
                    again = call(p)
                    ms = [(time.perf_counter() - t) * 1000]
                    if timed:
                        _warm(lambda: call(p))
                        ms = []                      # a call of the audio case is some three hundred blocks
                        for _ in range(MATRIX_CALLS if rt != "afx" else 1):
                            t = time.perf_counter()
                            call(p)
                            ms.append((time.perf_counter() - t) * 1000)
                    out[name] = {"out": first_out, "again": again, "first_ms": round(first, 1),
                                 # (a run on a CPU has one pass each way, and its second call's time)
                                 "p50_ms": _timings(ms)["p50_ms"] if timed or not MATRIX_ROUNDS else None}
                except WorkerError as e:
                    out[name] = {"error": str(e)}
                    if not client.alive():
                        raise
        except WorkerError as e:
            for name, _, _ in cases:
                out.setdefault(name, {"error": str(e)})
        finally:
            for p in proxies.values():
                try:
                    p.close()
                except Exception:  # noqa: BLE001
                    pass
            if client is not None:
                client.stop()
        return out, fake

    def _stage_report(self) -> dict:
        write_report(self.root, self.state)
        return {"status": "pass", "summary": str(self.root / "report.md")}


# -- helpers -----------------------------------------------------------------------------------------

def _answered(call, patience: Optional[float] = None):
    """The call's answer, asked again while NVIDIA's runtime says it is loading or busy. A block of
    audio asked for in the moments after its own model was loaded is told to come back, as the
    microphone's is: the test waits for what a live caller goes on without. (1.1.24's performance
    stage failed on an RX 9070 XT for one line: "audio_noise_and_echo: NVIDIA's runtime is loading
    a model", its own.)"""
    from ..nvidia.worker.client import Loading
    end = time.monotonic() + (ANSWER_PATIENCE if patience is None else patience)
    while True:
        try:
            return call()
        except Loading:
            if time.monotonic() > end:
                raise
            time.sleep(0.02)


def _counter_notes(g: dict) -> list:
    """What the counters say that changes how a stage's figures are to be read, in words."""
    out = []
    other = g.get("other_processes_on_compute")
    if other and other.get("mean_percent", 0) >= 5:
        top = (other.get("processes") or [{}])[0]
        out += ["", f"While this stage ran, other programs used {other['mean_percent']:g}% of the GPU's compute "
                    f"engine on average (the busiest, process {top.get('pid', '?')}: {top.get('mean_percent', 0):g}%, "
                    f"at most {top.get('peak_percent', 0):g}%). Its timings are short by what they took."]
    mem = g.get("system_memory") or {}
    if mem.get("least_available_mib", 1 << 30) < 2048 or mem.get("peak_committed_percent", 0) > 90:
        out += ["", f"The computer's memory was nearly used up during this stage: {mem.get('least_available_mib', '?')} "
                    f"MiB free at the least, {mem.get('peak_committed_percent', '?')}% of what it can commit at the most."]
    shared = {k: v for k, v in (g.get("peak_shared_gpu_memory_mib") or {}).items() if v >= 512}
    if shared:
        out += ["", f"The GPU borrowed up to {max(shared.values()):g} MiB of the computer's memory (its own was "
                    "full, or nearly): everything on it is slower while it does."]
    return out


def _warm(call, seconds: Optional[float] = None) -> None:
    """Calls that are not timed, for WARM_SECONDS: the GPU's clocks go down while a model loads."""
    end = time.monotonic() + (WARM_SECONDS if seconds is None else seconds)
    while time.monotonic() < end:
        call()


def _matrix_speeds(details: dict) -> dict:
    """Says of each case in `details` what the matrix instructions did to its speed: "speedup" (the
    medians' ratio) and "speed", which is "same code" for the cases that have none of the multiplies,
    and "faster" or "slower" only where every pass with them is on that side of every pass without
    and the ratio is larger than those cases, the same code, measured apart ("error", which is
    returned). Without such a case nothing is known of the error and nothing is claimed."""
    ratios = []
    for name in MATRIX_CONTROLS:
        v = details.get(name) or {}
        ms = [x for way in ("emulated", "matrix") for x in (v.get(way) or {}).get("passes_ms") or []]
        if ms and min(ms) > 0:
            ratios.append(max(ms) / min(ms))
    error = max(ratios) if ratios else None
    for name, v in details.items():
        off, on = ((v.get(way) or {}).get("passes_ms") or [] for way in ("emulated", "matrix"))
        if not off or not on:
            continue
        a, b = statistics.median(off), statistics.median(on)
        v["speedup"] = round(a / b, 2) if b else None
        v["speed"] = ("same code" if name in MATRIX_CONTROLS else
                      "no clear difference" if error is None or not a or not b else
                      "faster" if max(on) < min(off) and a / b > error else
                      "slower" if min(on) > max(off) and b / a > error else "no clear difference")
    return {"error": round(error, 2) if error is not None else None}


def _passes(way: dict) -> str:
    """The passes' times for the report's table; a result kept from before 1.1.28 has one."""
    return " / ".join(f"{x:g}" for x in way.get("passes_ms") or [way["p50_ms"]])


def _settle(runner, frame) -> None:
    """Live noise removal gives NVIDIA's model a smaller picture when its frames take too long,
    after SLOW_FRAMES of them, and the model is then loaded at that size. Run frames until it has
    chosen, so that the frames that are timed are all what a user ends up with (the effect's line
    in "ran" says which size that is, and what the frame's own size took)."""
    nr = runner.effect("video_noise_removal")
    if nr is None or not hasattr(nr, "SLOW_FRAMES"):
        return
    for _ in range(len(nr.HEIGHTS)):
        before = nr.height
        for _ in range(nr.SLOW_FRAMES + 2):
            runner.process(frame.copy())
        if nr.height == before:
            return


def _reverb(x: np.ndarray, rt60: float = 0.5, sr: int = 48000) -> np.ndarray:
    """A reproducible synthetic room: exponentially decaying noise impulse response."""
    rng = np.random.default_rng(7)
    n = int(rt60 * sr)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * np.arange(n) / n).astype(np.float32)
    ir[0] = 1.0
    ir /= np.sqrt((ir ** 2).sum())
    y = np.convolve(x, ir)[:len(x)].astype(np.float32)
    return (y / (np.abs(y).max() + 1e-9) * 0.5).astype(np.float32)


def _test_frame(w: int = 1280, h: int = 720) -> np.ndarray:
    """A reproducible frame: background gradient and a person-sized ellipse with texture."""
    yy, xx = np.mgrid[0:h, 0:w]
    f = np.zeros((h, w, 3), np.uint8)
    f[..., 0] = (xx * 255 // w).astype(np.uint8)
    f[..., 1] = (yy * 255 // h).astype(np.uint8)
    f[..., 2] = 90
    m = ((xx - w / 2) / (w / 6)) ** 2 + ((yy - h * 0.6) / (h / 2.5)) ** 2 < 1
    rng = np.random.default_rng(5)
    f[m] = rng.integers(120, 230, (int(m.sum()), 3), dtype=np.uint8)
    return f


def _same_output(a, b) -> bool:
    """Two outputs of a model the same to the bit: arrays of the same shape, type and bytes, or the
    same list (face boxes)."""
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(
            _same_output(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _frame_case(fn, frame: np.ndarray, name: str, fake: bool, save: Optional[Path]) -> dict:
    ms, res = [], None
    for _ in range(max(2, FRAME_CALLS)):
        t = time.perf_counter()
        res = fn()
        ms.append((time.perf_counter() - t) * 1000)
    if isinstance(res, list):
        ok = all(len(b) == 4 and all(np.isfinite(b)) for b in res)
        detail = {"boxes": len(res)}
    else:
        a = np.asarray(res)
        ok = bool(np.isfinite(a.astype(np.float64)).all()) and a.shape[:2] == frame.shape[:2]
        if name == "matte":
            ok = ok and float(a.min()) >= 0.0 and float(a.max()) <= 1.0
        detail = {"shape": list(a.shape), "dtype": a.dtype.name, "mean": round(float(a.mean()), 3)}
        if save is not None:
            save.mkdir(parents=True, exist_ok=True)
            try:
                import cv2
                img = (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.dtype != np.uint8 else a
                cv2.imwrite(str(save / f"{name}.png"), img)
            except Exception:  # noqa: BLE001
                pass
    return {"status": "not_hardware" if fake else ("pass" if ok else "fail"), "well_formed": ok,
            "timing": _timings(ms[1:]), "first_call_ms": round(ms[0], 1), **detail}


def _profile_line(path: Path, offset: int) -> Optional[dict]:
    """The first launch profile ZLUDA wrote to its log after `offset` bytes."""
    try:
        with path.open("rb") as f:
            f.seek(offset)
            for raw in f:
                if b"launch_profile" not in raw:
                    continue
                try:
                    d = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(d, dict) and d.get("status") == "launch_profile":
                    return d
    except OSError:
        pass
    return None


def _profile_per_frame(before: dict, after: dict, frames: int, most: int = 25) -> dict:
    """What `frames` frames added between two profiles (each holds the totals since the worker
    started), for one frame: the launches, the milliseconds in launch calls and the milliseconds
    waited for the GPU, and the kernels that took most. A profile names its 60 longest kernels; one
    that `before` does not name counts from zero."""
    def shape(k: dict) -> tuple:
        return k.get("kernel"), tuple(k.get("grid") or ()), tuple(k.get("block") or ())
    was = {shape(k): k for k in before.get("kernels") or []}
    rows = []
    for k in after.get("kernels") or []:
        b = was.get(shape(k), {})
        n = k.get("launches", 0) - b.get("launches", 0)
        if n <= 0:
            continue
        rows.append({"kernel": k.get("kernel"), "grid": k.get("grid"), "block": k.get("block"),
                     "launches": round(n / frames, 2),
                     "wait_ms": round((k.get("wait_ms", 0.0) - b.get("wait_ms", 0.0)) / frames, 3),
                     "call_ms": round((k.get("call_ms", 0.0) - b.get("call_ms", 0.0)) / frames, 3)})
    rows.sort(key=lambda r: -(r["wait_ms"] + r["call_ms"]))

    def total(field: str) -> float:
        return (after.get(field, 0) - before.get(field, 0)) / frames
    return {"frames": frames, "launches_per_frame": round(total("launches"), 1),
            "call_ms_per_frame": round(total("call_ms"), 3), "wait_ms_per_frame": round(total("wait_ms"), 3),
            "shapes": after.get("shapes"), "captured_launches": after.get("captured", 0) - before.get("captured", 0),
            "kernels": rows[:most]}


STATUS_TEXT = {"pass": "passed", "fail": "FAILED", "error": "ERROR", "skipped": "not run",
               "not_hardware": "not hardware evidence (test stand-in)"}


def write_report(root: Path, state: dict) -> Path:
    st = state["stages"]
    lines = [f"# {APP_NAME} hardware test", "", f"{state.get('app')}, started {state.get('started')}", ""]
    env = (st.get("environment") or {}).get("details") or {}
    rep = env.get("report") or {}
    gpu = (st.get("gpu") or {}).get("details", {}).get("hello", {}).get("cuda") or {}
    lines += ["| | |", "|---|---|",
              f"| GPU | {(rep.get('gpu') or {}).get('name', '?')} (driver {(rep.get('gpu') or {}).get('driver', '?')}) |",
              f"| Path | {rep.get('path', '?')} |",
              f"| CUDA device seen by NVIDIA's runtimes | {gpu.get('name', '?')} |",
              f"| Translator | {env.get('translator_version', '?')} |", ""]
    lines += ["| Stage | Result | Summary |", "|---|---|---|"]
    for name in STAGES[:-1]:
        r = st.get(name)
        lines.append(f"| {name} | {STATUS_TEXT.get(r['status'], r['status']) if r else 'not run'} | "
                     f"{(r or {}).get('summary', '').replace('|', '/')} |")
    lines += ["", "A stage that ran on this GPU through NVIDIA's runtime is hardware evidence for this "
              "GPU, driver and build only. Video and AR checks are well-formedness and timing checks; "
              "their pictures are in video/ for review. Audio is scored against the clean reference.", ""]
    tr = (st.get("translator") or {}).get("details") or {}
    if tr.get("failures") or tr.get("corpus_errors"):
        cell = lambda v: str(v or "").replace("|", "/")[:240]                     # noqa: E731
        lines += ["## translator", ""]
        if tr.get("failures"):
            lines += ["Test kernels that did not give the expected output:", "",
                      "| Kernel | Result | Detail |", "|---|---|---|"]
            lines += [f"| {cell(k.get('name'))} | {cell(k.get('status'))} | {cell(k.get('detail'))} |"
                      for k in tr["failures"]]
            lines.append("")
        if tr.get("corpus_errors"):
            lines += ["Test kernels whose expected output is wrong in this translator build's corpus. What the "
                      "GPU returned is right; the corpus is corrected in the translator and comes with its "
                      "next build.", "", "| Kernel | What the test reported | Why the test is wrong |", "|---|---|---|"]
            lines += [f"| {cell(k.get('name'))} | {cell(k.get('detail'))} | {cell(k.get('why'))} |"
                      for k in tr["corpus_errors"]]
            lines.append("")
    perf = (st.get("performance") or {}).get("details") or {}
    if perf:
        lines += ["## performance", "", "As the application runs them, with nothing recorded. Milliseconds are for one "
                  "frame; the worker's figures say where it spent them (download includes the wait for the GPU).", "",
                  "| Case | Result | Frames a second | p50 ms | p99 ms | First frame ms | In the worker |", "|---|---|---|---|---|---|---|"]
        for k, v in perf.items():
            if k in ("gpu", "matrix_instructions") or k.startswith("profile_"):
                continue
            t = v.get("timing") or {}
            where = "; ".join(f"{who}: " + ", ".join(f"{a} {b:g}" for a, b in d.items() if a != "frames")
                              for who, d in (v.get("worker_ms_per_frame") or {}).items() if d)
            if where and v.get("processes") == 2:
                where += "; two worker processes"
            lines.append(f"| {k} | {STATUS_TEXT.get(v.get('status'), v.get('status'))} | {v.get('fps', '')} | "
                         f"{t.get('p50_ms', '')} | {t.get('p99_ms', '')} | {v.get('first_frame_ms', '')} | "
                         f"{(where or v.get('why', '')).replace('|', '/')[:300]} |")
        g = perf.get("gpu")
        if g:
            lines += ["", f"GPU counters: `{json.dumps(g, default=str)[:600]}`"] + _counter_notes(g)
        lines.append("")
        m = perf.get("matrix_instructions")
        if m:
            lines += ["### The GPU's matrix instructions", "",
                      "Information for the compatibility layer's next step, not a test of anything in use: which "
                      "element of a 16x16 matrix RDNA4's matrix instructions keep in which lane's register. "
                      f"{STATUS_TEXT.get(m.get('status'), m.get('status'))}: {m.get('summary', '')}.", ""]
            for kind, r in (m.get("kinds") or {}).items():
                lines.append(f"* `{kind}`: " + (r.get("error") or
                             f"{'confirmed by a multiply of random matrices' if r.get('verified') else 'NOT confirmed'}; "
                             f"{r.get('plain', '')}"
                             + ("" if r.get("lanes_in_thread_order", True) else "; threads are not in lane order")))
            lines.append("")
        for k, v in perf.items():
            if not k.startswith("profile_"):
                continue
            lines += [f"### {k[len('profile_'):]}: where the GPU's time goes", ""]
            if "kernels" not in v:
                lines += [f"{STATUS_TEXT.get(v.get('status'), v.get('status'))}: {v.get('why', '')}", ""]
                continue
            lines += [f"Every launch waited for alone (ZLUDA's launch profile), over {v['frames']} frames. In a frame: "
                      f"{v['launches_per_frame']:g} launches, {v['call_ms_per_frame']:g} ms in the launch calls and "
                      f"{v['wait_ms_per_frame']:g} ms waiting for the GPU, over {v.get('shapes')} kernels and shapes.", "",
                      "| Kernel | Grid | Block | Launches | Waiting ms | Calls ms |", "|---|---|---|---|---|---|"]
            for r in v["kernels"]:
                name = str(r.get("kernel"))
                lines.append(f"| `{name if len(name) <= 96 else name[:46] + '...' + name[-47:]}` | "
                             f"{'x'.join(map(str, r.get('grid') or []))} | {'x'.join(map(str, r.get('block') or []))} | "
                             f"{r['launches']:g} | {r['wait_ms']:g} | {r['call_ms']:g} |")
            lines.append("")
    mx = st.get("matrix") or {}
    if mx.get("details"):
        lines += ["## RDNA4 matrix instructions", "",
                  "Each of NVIDIA's models with the setting \"RDNA4 matrix instructions\" off (ZLUDA emulates "
                  "NVIDIA's int8 multiply) and on (the GPU's own matrix instructions do it), the same input both "
                  "ways. The output must be the same byte for byte. On a GPU that is not RDNA4 both ways run the "
                  "same code. Each way is timed in turns, each pass in a new worker after a second of "
                  "calls that are not timed. SuperRes and audio noise removal have none of those multiplies: they "
                  "run the same code both ways, how far apart they measure is the test's own error, and only a "
                  f"larger difference is called one. {STATUS_TEXT.get(mx.get('status'), mx.get('status'))}: {mx.get('summary', '')}.", "",
                  "| Case | Result | Same output | Off ms | On ms | Speed-up | With them on | First call off / on ms |",
                  "|---|---|---|---|---|---|---|---|"]
        for k, v in mx["details"].items():
            if k == "gpu":
                continue
            if "emulated" not in v:
                lines.append(f"| {k} | {STATUS_TEXT.get(v.get('status'), v.get('status'))} | | | | | | "
                             f"{str(v.get('why', '')).replace('|', '/')[:300]} |")
                continue
            lines.append(f"| {k} | {STATUS_TEXT.get(v.get('status'), v.get('status'))} | "
                         f"{'yes' if v.get('same_output') else 'NO'}"
                         f"{'' if v.get('repeatable', True) else ' (one way gave two outputs for the same frames)'} | "
                         f"{_passes(v['emulated'])} | {_passes(v['matrix'])} | {v.get('speedup', '')} | "
                         f"{v.get('speed', '')} | "
                         f"{v['emulated']['first_ms']} / {v['matrix']['first_ms']} |")
        lines.append("")
    for name in ("inference", "combined"):
        d = (st.get(name) or {}).get("details") or {}
        if d:
            lines += [f"## {name}", "", "| Case | Result | Details |", "|---|---|---|"]
            for k, v in d.items():
                if k == "gpu":
                    continue
                extra = {kk: vv for kk, vv in v.items() if kk not in ("status",)}
                lines.append(f"| {k} | {STATUS_TEXT.get(v.get('status'), v.get('status'))} | "
                             f"`{json.dumps(extra, default=str)[:400]}` |")
            g = d.get("gpu")
            if g:
                lines += ["", f"GPU counters: `{json.dumps(g, default=str)[:600]}`"] + _counter_notes(g)
            lines.append("")
    path = root / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "results.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    return path


#: of a log longer than this, the export has the end: the latest lines are the ones that matter, and
#: the translator's log had grown to 33 MB in a few days of use
EXPORT_TAIL = 16 << 20

#: Windows' System log: a stop error (BugCheck), a restart that no shutdown came before (Kernel-Power
#: 41, EventLog 6008), the display driver stopping and recovering (Display 4101)
_SYSTEM_EVENTS = ("System", "*[System[(EventID=41 or EventID=1001 or EventID=6008 or EventID=4101) and "
                            "TimeCreated[timediff(@SystemTime) <= 604800000]]]")
#: and its Application log: a program that crashed or hung, and Windows' reports of a GPU that hung
#: (LiveKernelEvent). Only the entries that name this application or the GPU's software are kept.
_APPLICATION_EVENTS = ("Application", "*[System[(EventID=1000 or EventID=1001 or EventID=1002) and "
                                      "TimeCreated[timediff(@SystemTime) <= 604800000]]]")
_OURS = re.compile(r"openbroadcast|zluda|nvcuda|amdhip|amdkmdag|atikmdag|amdxc|LiveKernelEvent|sasslift", re.I)


def _wevtutil(log: str, query: str, count: int = 40) -> str:
    """Windows' own event query tool (it ships with Windows; the System and Application logs are
    readable without administrator rights). "" off Windows or if it cannot be run."""
    if os.name != "nt":
        return ""
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wevtutil.exe"
    try:
        r = subprocess.run([str(exe), "qe", log, f"/q:{query}", f"/c:{count}", "/rd:true", "/f:text"],
                           capture_output=True, timeout=15, creationflags=0x08000000 if sys.platform == "win32" else 0)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.decode("utf-8", errors="replace") if r.returncode == 0 else ""


def system_events() -> str:
    """What Windows recorded in the last seven days about the computer stopping, the display
    driver being reset and this application's processes crashing: when a test ends with the
    computer going down, this is where the reason is. Newest first."""
    out = []
    system = _wevtutil(*_SYSTEM_EVENTS).strip()
    if system:
        out += ["# Windows System log: stop errors, restarts without a shutdown, display driver resets", "", system, ""]
    blocks = re.split(r"(?m)^(?=Event\[\d+\]:?\s*$)", _wevtutil(*_APPLICATION_EVENTS))
    ours = [b.strip() for b in blocks if _OURS.search(b)]
    if ours:
        out += ["# Windows Application log: crashes and hangs of this application and of the GPU's software", "",
                "\n\n".join(ours), ""]
    return "\n".join(out)


def _export_text(f: Path, pats: list) -> str:
    """The file's text with what identifies the user removed; of a very long one, its end."""
    from .privacy import redact
    size = f.stat().st_size
    with open(f, "rb") as fh:
        note = ""
        if size > EXPORT_TAIL:
            fh.seek(size - EXPORT_TAIL)
            fh.readline()                                  # from the start of a line
            note = f"[the first {(size - EXPORT_TAIL) / (1 << 20):.0f} MB of this file's {size / (1 << 20):.0f} MB are left out]\n"
        data = fh.read()
    # line ends as read_text gives them: the same file exports the same from Windows and from anywhere
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return note + redact(text, pats)


def progress_file() -> Path:
    """Where an export says what it is about to do, each line on the disk before it does it. After
    an export that ended with the computer going down, its last line is what it was doing."""
    return logs_dir() / "export-progress.log"


class _Trail:
    def __init__(self, path: Path, say):
        self.path, self.say = path, say
        self.fh = None
        try:
            self.fh = open(path, "w", encoding="utf-8")
        except OSError:
            pass

    def __call__(self, what: str, show: bool = False) -> None:
        if show:
            self.say(what)
        if self.fh is not None:
            try:
                self.fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {what}\n")
                self.fh.flush()
                os.fsync(self.fh.fileno())
            except (OSError, ValueError):
                pass

    def close(self) -> None:
        if self.fh is not None:
            try:
                self.fh.close()
            except OSError:
                pass


def unfinished_export() -> str:
    """The trail of the last export if it did not reach its end, else ""."""
    try:
        text = progress_file().read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = text.strip().splitlines()
    return text if lines and not lines[-1].endswith(FINISHED) else ""


FINISHED = "finished"


def export(root: Path, progress=None) -> Path:
    """A zip to share: the report, results, logs and the translator's results, with the home
    folder, user name and computer name removed, the pictures NVIDIA's models made of the test's
    own drawn frame (video/: nothing in them comes from a camera), and what Windows recorded about
    the computer or the display driver going down. No audio and no binaries.

    1.1.22's export ended, twice, with the computer going down, and what it had written by then
    was neither the application's logs nor anything that said what it had been doing. So: what
    Windows recorded about earlier crashes goes in first, then where the last export stopped if
    it did not finish, then the report and the application's logs; every file is on the disk
    before the next is read; each step is written to a trail (progress_file) before it is taken.
    A source that cannot be read is named in export-notes.txt and does not stop the rest."""
    from .privacy import private_patterns, redact
    last = unfinished_export()
    trail = _Trail(progress_file(), progress or (lambda m: None))
    trail(f"export of {root.name} by {APP_NAME} {APP_VERSION}")
    if last:
        log.warning("the last export did not finish; it stopped after: %s", last.strip().splitlines()[-1])
    pats = private_patterns()
    z = root / "hardware-test-export.zip"
    text = {".md", ".json", ".jsonl", ".txt", ".log", ".csv"}
    logs = [logs_dir() / "openbroadcast.log", *sorted(logs_dir().glob("nvidia-worker*.log")),
            logs_dir() / "nvafx.log", logs_dir() / "translator.jsonl"]
    first = [root / n for n in ("report.md", "results.json", "state.json")]
    rest = [f for f in sorted(root.rglob("*"))
            if f.is_file() and f.suffix.lower() in text and f != z and f not in first]
    notes: list[str] = []
    try:
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            def put(name: str, make) -> None:
                trail(f"reading {name}")
                try:
                    data = make()
                    if data is None:
                        return
                    if isinstance(data, Path):
                        zf.write(data, name)
                    else:
                        zf.writestr(name, data)
                    zf.fp.flush()
                    os.fsync(zf.fp.fileno())               # on the disk, whatever happens next
                except Exception as e:  # noqa: BLE001  (one unreadable source does not lose the rest)
                    notes.append(f"{name}: {type(e).__name__}: {e}")

            trail("Windows' record of crashes and display driver resets", show=True)
            put("system-events.txt", lambda: redact(system_events(), pats) or None)
            if last:
                put("last-export-progress.txt", lambda: redact(last, pats))
            trail("the report and the application's logs", show=True)
            for f in first:
                if f.is_file():
                    put(str(f.relative_to(root)), lambda f=f: _export_text(f, pats))
            for f in logs:
                if f.is_file():
                    put(f"app-logs/{f.name}", lambda f=f: _export_text(f, pats))
            trail("the test's logs", show=True)
            for f in rest:
                put(str(f.relative_to(root)), lambda f=f: _export_text(f, pats))
            for f in sorted((root / "video").glob("*.png")):      # what the models answered, to compare
                if f.is_file() and f.stat().st_size < 8 << 20:    # with the same frame run elsewhere
                    put(f"video/{f.name}", lambda f=f: f)
            src = trace_source(root)
            if src is not None:
                trail("the summary of ZLUDA's trace", show=True)
                from .zluda_trace import summarize
                put("zluda-trace-summary.txt", lambda: redact(summarize(src), pats))
            if notes:
                put("export-notes.txt", lambda: redact("Could not be included:\n" + "\n".join(notes) + "\n", pats))
            trail("closing the zip")
        trail(FINISHED)
    finally:
        trail.close()
    return z
