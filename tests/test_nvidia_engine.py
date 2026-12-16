"""The NVIDIA Audio Effects engine (openbroadcast/nvidia) against a stand-in library.

NVIDIA's runtime is not available here, so a small C library implementing NvAFX's public API
(nvAudioEffects.h) stands in for it: it checks the call sequence NVIDIA's effects_demo sample uses
and scales each frame by the intensity ratio, so the marshalling of every argument is visible.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

STUB = r"""
#include <stdlib.h>
#include <string.h>
typedef struct { char effect[32]; char model[512]; float intensity; int loaded; unsigned frame; long runs; } fx;
static unsigned frame_size(void) { const char *e = getenv("STUB_FRAME"); return e ? (unsigned)atoi(e) : 480; }
int NvAFX_CreateEffect(const char *code, void **h) {
    if (strcmp(code, "denoiser") && strcmp(code, "dereverb") && strcmp(code, "dereverb_denoiser")) return 6;
    fx *f = calloc(1, sizeof(fx)); strncpy(f->effect, code, 31); f->intensity = 1.0f; *h = f; return 0; }
int NvAFX_DestroyEffect(void *h) { free(h); return 0; }
int NvAFX_SetString(void *h, const char *p, const char *v) {
    if (strcmp(p, "model_path")) return 3; strncpy(((fx *)h)->model, v, 511); return 0; }
int NvAFX_SetU32(void *h, const char *p, unsigned v) {
    (void)h; return (!strcmp(p, "num_streams") && v == 1) || (!strcmp(p, "use_default_gpu") && v == 1) ? 0 : 3; }
int NvAFX_SetFloat(void *h, const char *p, float v) {
    if (strcmp(p, "intensity_ratio") || v < 0 || v > 1) return 3; ((fx *)h)->intensity = v; return 0; }
int NvAFX_Load(void *h) {
    fx *f = h; const char *m = f->model;
    for (const char *c = f->model; *c; ++c) if (*c == '/' || *c == '\\') m = c + 1;  /* both separators */
    char want[64]; strcpy(want, f->effect); strcat(want, "_48k.trtpkg");
    if (strcmp(m, want)) return 8;
    f->frame = frame_size(); f->loaded = 1; return 0; }
int NvAFX_GetU32(void *h, const char *p, unsigned *v) {
    fx *f = h; if (!f->loaded) return 1;
    if (!strcmp(p, "input_sample_rate")) *v = 48000;
    else if (!strcmp(p, "num_input_samples_per_frame") || !strcmp(p, "num_output_samples_per_frame")) *v = f->frame;
    else if (!strcmp(p, "num_input_channels") || !strcmp(p, "num_output_channels")) *v = 1;
    else return 3;
    return 0; }
int NvAFX_Run(void *h, const float **in, float **out, unsigned n, unsigned ch) {
    fx *f = h; if (!f->loaded || n != f->frame || ch != 1) return 3;
    for (unsigned i = 0; i < n; ++i) out[0][i] = in[0][i] * f->intensity;
    f->runs++; return 0; }
int NvAFX_Reset(void *h) { ((fx *)h)->runs = 0; return 0; }
"""


def _private(prefix: str):
    """A stand-in runtime folder where the app accepts runtimes: in this user's data folder
    (openbroadcast.nvidia.trusted_location); any other folder is refused, as other users could plant
    DLLs there."""
    import tempfile
    from pathlib import Path
    from openbroadcast.core.paths import data_dir
    (data_dir() / "runtimes").mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=data_dir() / "runtimes"))


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    d = _private("afx-runtime")
    (d / "stub.c").write_text(STUB)
    from openbroadcast.nvidia.afx import NvAFX
    # the binding's own file name for this platform (NVAudioEffects.dll on Windows)
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-o", str(d / NvAFX.LIBRARY), str(d / "stub.c")],
                   check=True)
    (d / "models").mkdir()
    for stem in ("denoiser_48k", "dereverb_48k", "dereverb_denoiser_48k"):
        (d / "models" / f"{stem}.trtpkg").write_bytes(b"\0")
    return d


def test_runs_nvidia_model_frame_by_frame(runtime):
    from openbroadcast.nvidia.afx import MaxineAudioEffect
    eff = MaxineAudioEffect("noise_removal", runtime)
    assert eff.backend == "nvidia-maxine" and eff.latency == 0
    eff.configure({"strength": 0.25})
    x = np.random.default_rng(1).uniform(-1, 1, 480).astype(np.float32)
    np.testing.assert_array_equal(eff.process(x), x * np.float32(0.25))
    eff.close()


def test_other_frame_sizes_are_buffered(runtime, monkeypatch):
    from openbroadcast.nvidia.afx import MaxineAudioEffect
    monkeypatch.setenv("STUB_FRAME", "512")
    eff = MaxineAudioEffect("room_echo_removal", runtime)
    assert eff.latency == 512
    eff.configure({"strength": 0.5})
    x = np.random.default_rng(2).uniform(-1, 1, 480 * 20).astype(np.float32)
    y = np.concatenate([eff.process(x[i:i + 480]) for i in range(0, len(x), 480)])
    assert len(y) == len(x)
    np.testing.assert_array_equal(y[512:], x[:-512] * np.float32(0.5))
    assert not y[:512].any()
    eff.close()


def test_chain_selects_the_engine_and_falls_back(runtime, monkeypatch):
    from openbroadcast.audio import effects
    from openbroadcast.nvidia import afx
    monkeypatch.setattr(effects, "NoiseRemoval", _Open)
    monkeypatch.setattr(effects, "StudioVoice", lambda dl: _Open("studio_voice"))
    nv = effects.create_effect("noise_removal", False, "nvidia", str(runtime))
    assert isinstance(nv, afx.MaxineAudioEffect)
    nv.close()
    # no public NVIDIA model: OpenBroadcast's own, and it says so
    sv = effects.create_effect("studio_voice", False, "nvidia", str(runtime))
    assert getattr(sv, "backend", "") != "nvidia-maxine"
    # no runtime configured
    monkeypatch.delenv("OPENBROADCAST_NVIDIA_AFX", raising=False)
    nr = effects.create_effect("noise_removal", False, "nvidia", None)
    assert getattr(nr, "backend", "") != "nvidia-maxine"
    assert "Audio Effects runtime is not set up" in nr.nvidia_fallback
    assert "no model" in sv.nvidia_fallback
    chain = effects.AudioChain("microphone", allow_download=False, engine="nvidia", nvidia_dir=str(runtime))
    chain.update({"noise_removal": {"strength": 1.0}})
    assert chain.backend_info() == {"noise_removal": {"engine": "nvidia-maxine", "detail": "denoiser_48k",
                                                      "fallback": None, "error": None}}
    chain.reload(engine="openbroadcast")
    chain.update({"noise_removal": {"strength": 1.0}})
    info = chain.backend_info()["noise_removal"]
    assert info["engine"] == "openbroadcast" and info["fallback"] is None   # chosen, not a fallback


def test_errors_name_the_status(runtime):
    from openbroadcast.nvidia.afx import NvAFX, NvAfxEffect, NvAFXError
    api = NvAFX(runtime)
    with pytest.raises(NvAFXError, match="EFFECT_NOT_AVAILABLE"):
        NvAfxEffect(api, b"aec", runtime / "models" / "denoiser_48k.trtpkg")
    with pytest.raises(NvAFXError, match="MODEL_LOAD_FAILED"):
        NvAfxEffect(api, b"denoiser", runtime / "models" / "dereverb_48k.trtpkg")


class _Open:
    """Stands in for OpenBroadcast's own effect, which would load ONNX models."""
    backend = "openbroadcast"
    latency = 0

    def __init__(self, eid, allow_download=False):
        self.effect_id = eid

    def configure(self, params):
        pass

    def process(self, x):
        return x

    def reset(self):
        pass


def test_command_line_processes_a_file_and_compares(runtime, tmp_path):
    import json
    import subprocess
    import sys
    import wave
    rng = np.random.default_rng(3)
    x = (rng.uniform(-0.5, 0.5, 48000) * 32767).astype("<i2")
    src = tmp_path / "in.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(x.tobytes())
    out1, out2 = tmp_path / "a.wav", tmp_path / "b.wav"
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "-m", "openbroadcast.nvidia.afx", "--runtime", str(runtime), "--input", str(src)]
    r1 = subprocess.run(cmd + ["--out", str(out1), "--strength", "0.5"], capture_output=True, text=True, cwd=root)
    rec = json.loads(r1.stdout.strip().splitlines()[-1])
    assert r1.returncode == 0 and rec["status"] == "ok" and rec["frames"] == 100, r1.stdout + r1.stderr
    r2 = subprocess.run(cmd + ["--out", str(out2), "--strength", "0.5", "--compare", str(out1)],
                        capture_output=True, text=True, cwd=root)
    assert json.loads(r2.stdout.strip().splitlines()[-1])["compare"]["identical"] is True


# -- Video Effects ------------------------------------------------------------------------
VFX_STUB = r"""
#include <stdlib.h>
#include <string.h>
typedef struct { unsigned width, height; int pitch; int pixelFormat, componentType;
  unsigned char pixelBytes, componentBytes, numComponents, planar, gpuMem, colorspace, reserved[2];
  void *pixels, *deletePtr, *deleteProc; unsigned long long bufferBytes; } Img;
static int ncomp(int f) { return f == 2 ? 1 : 3; }
static int cbytes(int t) { return t == 7 ? 4 : 1; }
int NvCVImage_Init(Img *im, unsigned w, unsigned h, int pitch, void *px, int f, int t, unsigned layout, unsigned mem) {
  memset(im, 0, sizeof *im); im->width = w; im->height = h; im->pitch = pitch; im->pixels = px;
  im->pixelFormat = f; im->componentType = t; im->numComponents = ncomp(f); im->componentBytes = cbytes(t);
  im->planar = layout; im->gpuMem = mem;
  im->pixelBytes = layout ? cbytes(t) : ncomp(f) * cbytes(t); return 0; }
int NvCVImage_Alloc(Img *im, unsigned w, unsigned h, int f, int t, unsigned layout, unsigned mem, unsigned align) {
  (void)align; int pb = layout ? cbytes(t) : ncomp(f) * cbytes(t);
  size_t bytes = (size_t)w * pb * h * (layout ? ncomp(f) : 1);
  void *p = calloc(1, bytes); NvCVImage_Init(im, w, h, w * pb, p, f, t, layout, mem);
  im->deletePtr = p; im->bufferBytes = bytes; return 0; }
/* Work queued on a CUDA stream has not happened until the stream is waited for, or until later
   work on the same stream, which runs after it. An image written on one stream and read on another
   in between is read too early on a GPU: the stand-in refuses that (status 3). */
#define NPEND 64
static struct { const void *px; void *stream; } g_pend[NPEND];
static int races(const Img *im, void *stream) {
  for (int i = 0; i < NPEND; ++i) if (im->pixels && g_pend[i].px == im->pixels) return g_pend[i].stream && g_pend[i].stream != stream;
  return 0; }
static void written(const Img *im, void *stream) { int spare = -1;
  for (int i = 0; i < NPEND; ++i) { if (g_pend[i].px == im->pixels) { g_pend[i].stream = stream; return; }
    if (!g_pend[i].px && spare < 0) spare = i; }
  if (spare >= 0) { g_pend[spare].px = im->pixels; g_pend[spare].stream = stream; } }
void NvCVImage_Dealloc(Img *im) {
  for (int i = 0; i < NPEND; ++i) if (g_pend[i].px == im->pixels) g_pend[i].px = 0, g_pend[i].stream = 0;
  free(im->deletePtr); im->deletePtr = im->pixels = 0; }
static float get(const Img *im, unsigned x, unsigned y, int c) {
  const unsigned char *row = (const unsigned char *)im->pixels + (size_t)y * im->pitch
      + (im->planar ? (size_t)c * im->pitch * im->height : 0);
  size_t off = im->planar ? (size_t)x * im->componentBytes : (size_t)x * im->pixelBytes + c * im->componentBytes;
  return im->componentType == 7 ? *(const float *)(row + off) : (float)row[off]; }
static void put(Img *im, unsigned x, unsigned y, int c, float v) {
  unsigned char *row = (unsigned char *)im->pixels + (size_t)y * im->pitch
      + (im->planar ? (size_t)c * im->pitch * im->height : 0);
  size_t off = im->planar ? (size_t)x * im->componentBytes : (size_t)x * im->pixelBytes + c * im->componentBytes;
  if (im->componentType == 7) *(float *)(row + off) = v;
  else row[off] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v + 0.5f); }
int NvCVImage_Transfer(const Img *s, Img *d, float scale, void *stream, Img *tmp) {
  (void)tmp;
  if (s->width != d->width || s->height != d->height || s->numComponents != d->numComponents) return 1;
  if (races(s, stream)) return 3;
  for (unsigned y = 0; y < s->height; ++y) for (unsigned x = 0; x < s->width; ++x)
    for (int c = 0; c < s->numComponents; ++c) put(d, x, y, c, get(s, x, y, c) * scale);
  if (d->gpuMem) written(d, stream);
  return 0; }
/* NVIDIA's compositing arithmetic (its CPU code computes exactly this) */
int NvCVImage_Composite(const Img *fg, const Img *bg, const Img *mat, Img *dst, void *stream) {
  if (!fg->gpuMem || fg->gpuMem != bg->gpuMem || bg->gpuMem != mat->gpuMem) return 2;
  if (races(fg, stream) || races(bg, stream) || races(mat, stream)) return 3;
  written(dst, stream);
  for (unsigned y = 0; y < fg->height; ++y) for (unsigned x = 0; x < fg->width; ++x) {
    float m = get(mat, x, y, 0);
    for (int c = 0; c < 3; ++c) put(dst, x, y, c, (get(fg, x, y, c) * m + get(bg, x, y, c) * (255 - m)) / 255); }
  return 0; }
int NvCVImage_CompositeOverConstant(const Img *src, const Img *mat, const void *color, Img *dst, void *stream) {
  const unsigned char *col = color;
  if (races(src, stream) || races(mat, stream)) return 3;
  written(dst, stream);
  for (unsigned y = 0; y < src->height; ++y) for (unsigned x = 0; x < src->width; ++x) {
    float m = get(mat, x, y, 0);
    for (int c = 0; c < 3; ++c) put(dst, x, y, c, (get(src, x, y, c) * m + col[c] * (255 - m)) / 255); }
  return 0; }
typedef struct { char name[32]; int has_dir, has_state, loads; unsigned mode; float strength, loaded_strength;
                 Img *src, *src1, *dst; void *stream; } Fx;
int NvVFX_CreateEffect(const char *n, void **h) {
  if (strcmp(n, "GreenScreen") && strcmp(n, "BackgroundBlur") && strcmp(n, "Denoising") && strcmp(n, "SuperRes")) return 1;
  Fx *f = calloc(1, sizeof(Fx)); strncpy(f->name, n, 31); *h = f; return 0; }
void NvVFX_DestroyEffect(void *h) { free(h); }
/* BackgroundBlur is a filter with no model: NVIDIA's runtime answers -2 to a model folder for it */
int NvVFX_SetString(void *h, const char *p, const char *v) { (void)v; if (strcmp(p, "ModelDir")) return 1;
  if (!strcmp(((Fx *)h)->name, "BackgroundBlur")) return -2;
  ((Fx *)h)->has_dir = 1; return 0; }
int NvVFX_SetU32(void *h, const char *p, unsigned v) { if (strcmp(p, "Mode")) return 1; ((Fx *)h)->mode = v; return 0; }
int NvVFX_SetF32(void *h, const char *p, float v) { if (strcmp(p, "Strength")) return 1; ((Fx *)h)->strength = v; return 0; }
int NvVFX_SetImage(void *h, const char *p, Img *im) { Fx *f = h;
  if (!strcmp(p, "SrcImage0")) f->src = im; else if (!strcmp(p, "SrcImage1")) f->src1 = im;
  else if (!strcmp(p, "DstImage0")) f->dst = im; else return 1; return 0; }
int NvVFX_SetCudaStream(void *h, const char *p, void *s) { if (strcmp(p, "CudaStream")) return 1; ((Fx *)h)->stream = s; return 0; }
int NvVFX_AllocateState(void *h, void **s) { (void)h; *s = malloc(8); return 0; }
int NvVFX_DeallocateState(void *h, void *s) { (void)h; free(s); return 0; }
int NvVFX_SetStateObjectHandleArray(void *h, const char *p, void **s) { ((Fx *)h)->has_state = s && s[0] && !strcmp(p, "State"); return 0; }
/* a setting takes effect at Load, as in NVIDIA's runtime */
int NvVFX_Load(void *h) { Fx *f = h;
  if (!((f->has_dir || !strcmp(f->name, "BackgroundBlur")) && f->src && f->dst)) return 1;
  f->loaded_strength = f->strength; f->loads++; return 0; }
static size_t g_streams;
int NvVFX_CudaStreamCreate(void **s) { *s = (void *)(++g_streams); return 0; }
int NvVFX_CudaStreamDestroy(void *s) { (void)s; return 0; }
int NvVFX_CudaStreamSynchronize(void *s) {
  for (int i = 0; i < NPEND; ++i) if (g_pend[i].stream == s) g_pend[i].stream = 0;
  return 0; }
int stub_loads(void *h) { return ((Fx *)h)->loads; }
/* STUB_INTERFERE: Denoising's output shifts when another effect ran since its last run, the kind
   of cross-effect disturbance the stack test's replay has to catch */
static void *g_last;
int NvVFX_Run(void *h, int async) { Fx *f = h; (void)async; Img *s = f->src, *d = f->dst;
  float shift = getenv("STUB_INTERFERE") && g_last && g_last != h ? 1.0f / 255 : 0; g_last = h;
  if (races(s, f->stream) || (f->src1 && races(f->src1, f->stream))) return 3;
  written(d, f->stream);
  if (!strcmp(f->name, "SuperRes")) {   /* nearest neighbour into the larger output; mode 1 marks red */
    if (f->has_state || d->width <= s->width) return 1;
    for (unsigned y = 0; y < d->height; ++y) for (unsigned x = 0; x < d->width; ++x)
      for (int c = 0; c < 3; ++c) put(d, x, y, c, get(s, x * s->width / d->width, y * s->height / d->height, c)
                                         + (c == 2 && f->mode == 1 ? 1.0f / 255 : 0));
    return 0; }
  for (unsigned y = 0; y < s->height; ++y) for (unsigned x = 0; x < s->width; ++x) {
    if (!strcmp(f->name, "GreenScreen")) put(d, x, y, 0, get(s, x, y, 1) > 100 ? 255 : 0);
    else if (!strcmp(f->name, "BackgroundBlur")) { float m = get(f->src1, x, y, 0);
      /* the background goes to a grey that says which strength was loaded (0 at 0.5) */
      for (int c = 0; c < 3; ++c) put(d, x, y, c, m > 127 ? get(s, x, y, c) : (f->loaded_strength - 0.5f) * 100); }
    else { if (!f->has_state) return 1; for (int c = 0; c < 3; ++c) put(d, x, y, c, 1.0f - get(s, x, y, c) - shift); } }
  return 0; }
"""


@pytest.fixture(scope="module")
def vfx_runtime(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    d = _private("vfx-runtime")
    (d / "stub.c").write_text(VFX_STUB)
    from openbroadcast.nvidia.vfx import NvVFX
    for name in NvVFX.LIBS:
        subprocess.run([cc, "-shared", "-fPIC", "-O1", "-o", str(d / name), str(d / "stub.c")], check=True)
    (d / "models").mkdir()
    return d


def _frame(h=36, w=64, seed=4):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_video_models_marshal_frames(vfx_runtime):
    from openbroadcast.nvidia.vfx import MaxineVideo
    mv = MaxineVideo(vfx_runtime)
    f = _frame()
    matte = mv.matte(f)
    np.testing.assert_array_equal(matte, (f[..., 1] > 100).astype(np.float32))
    blurred = mv.blur(f, matte, 0.5)
    np.testing.assert_array_equal(blurred, np.where(matte[..., None] > 0.5, f, 0))
    # Denoising works on f32 planar images scaled by 1/255; the stand-in inverts them
    np.testing.assert_array_equal(mv.denoise(f, 1.0), 255 - f)
    # a new frame size reloads the effect
    g = _frame(20, 30, 5)
    np.testing.assert_array_equal(mv.denoise(g, 1.0), 255 - g)
    mv.close()


def test_blur_has_no_model_folder_and_its_strength_changes_on_the_loaded_effect(vfx_runtime):
    """NVIDIA's runtime refuses a model folder for BackgroundBlur (status -2; 1.1.19 set one, and blur
    failed on every GPU). Its strength is a setting of the filter: changing it keeps the effect."""
    from openbroadcast.nvidia.vfx import MaxineVideo
    mv = MaxineVideo(vfx_runtime)
    f = _frame()
    matte = np.zeros(f.shape[:2], np.float32)                  # all background: the output shows the strength
    assert np.all(mv.blur(f, matte, 0.5) == 0)
    fx = next(v for k, v in mv._fx.items() if k[0] == "BackgroundBlur")
    assert np.all(mv.blur(f, matte, 0.8) == 30)                # (0.8 - 0.5) * 100 in the stand-in
    assert np.all(mv.blur(f, matte, 0.6) == 10)
    assert [v for k, v in mv._fx.items() if k[0] == "BackgroundBlur"] == [fx]      # the same effect throughout
    mv.close()


def test_a_setting_used_before_is_still_loaded(vfx_runtime, monkeypatch):
    """Going back to the other GreenScreen mode or Denoising strength loads nothing: on a GPU a load
    is seconds at best. Another frame size closes what was loaded for the old one."""
    from openbroadcast.nvidia import vfx as binding
    made = []
    real = binding.NvVfxEffect.__init__

    def counting(self, api, effect, *a, **k):
        made.append((effect, k.get("mode"), k.get("strength")))
        real(self, api, effect, *a, **k)
    monkeypatch.setattr(binding.NvVfxEffect, "__init__", counting)
    mv = binding.MaxineVideo(vfx_runtime)
    f = _frame()
    for mode in (0, 1, 0, 1, 0):
        mv.matte(f, mode)
    for strength in (1.0, 0.0, 0.9, 0.2):
        mv.denoise(f, strength)
    assert made == [("GreenScreen", 0, None), ("GreenScreen", 1, None), ("Denoising", None, 1.0),
                    ("Denoising", None, 0.0)]
    mv.matte(_frame(20, 30), 0)
    assert [k[1:3] for k in mv._fx if k[0] == "GreenScreen"] == [(30, 20)]
    mv.close()


def test_everything_is_queued_on_one_stream(vfx_runtime):
    """The effects, the transfers between them and the compositing share the engine's stream, so
    they run in order with one wait a frame. (The stand-in refuses an image read on another stream
    than the one it was written on without a wait in between.)"""
    from openbroadcast.nvidia.vfx import MaxineVideo
    mv = MaxineVideo(vfx_runtime)
    f, bg = _frame(), _frame(seed=9)
    mv.chain(f, [("denoise", {"strength": 1.0}), ("matte", {"mode": 0}), ("blur", {"strength": 0.5})])
    mv.chain(f, [("matte", {"mode": 0}), ("composite", {})], background=bg)
    owners = [*mv._fx.values(), mv._comp, mv._car]
    assert len(owners) == 5 and all(o.stream.value == mv.stream.value for o in owners)
    mv.close()


def test_a_still_background_is_uploaded_once(vfx_runtime):
    from openbroadcast.nvidia.vfx import MaxineVideo, NvVFXError
    mv = MaxineVideo(vfx_runtime)
    f, bg = _frame(), _frame(seed=9)
    steps = [("matte", {"mode": 0}), ("composite", {})]
    with pytest.raises(NvVFXError, match="needs a background"):
        mv.chain(f, steps, keep_background=True)               # nothing was uploaded yet
    first, _ = mv.chain(f, steps, background=bg)
    again, _ = mv.chain(f, steps, keep_background=True)
    np.testing.assert_array_equal(again, first)
    g = _frame(seed=11)                                        # another frame over the kept picture
    kept, _ = mv.chain(g, steps, keep_background=True)
    sent, _ = mv.chain(g, steps, background=bg)
    np.testing.assert_array_equal(kept, sent)
    mv.close()


def test_the_engine_says_where_a_frames_time_went(vfx_runtime):
    from openbroadcast.nvidia.vfx import MaxineVideo
    mv = MaxineVideo(vfx_runtime)
    f = _frame()
    for _ in range(3):
        mv.chain(f, [("denoise", {"strength": 1.0}), ("matte", {"mode": 0}), ("blur", {"strength": 0.5})])
    st = mv.stats()
    assert st["frames"] == 3
    assert {"upload", "download", "gpu_copy", "Denoising", "GreenScreen", "BackgroundBlur"} <= set(st)
    assert all(v >= 0 for v in st.values())
    assert mv.stats() == {"frames": 0}
    mv.matte(f)
    assert mv.stats()["frames"] == 1
    mv.close()


def test_video_engine_feeds_the_camera_effects(vfx_runtime):
    from openbroadcast.nvidia import video_engine
    from openbroadcast.video import effects as fx
    from openbroadcast.video.vision import VisionHub
    assert video_engine("openbroadcast", str(vfx_runtime)) is None
    mv = video_engine("nvidia", str(vfx_runtime))
    assert mv is not None and mv.backend == "nvidia-maxine"
    hub = VisionHub()
    hub.set_maxine(mv)
    f = _frame()
    ctx = hub.context(f)
    np.testing.assert_array_equal(ctx.mask(), (f[..., 1] > 100).astype(np.float32))
    blur = fx.create_effect("background_blur")
    blur.configure({"strength": 0.5})
    np.testing.assert_array_equal(blur.process(f, hub.context(f)),
                                  np.where((f[..., 1] > 100)[..., None], f, 0))
    dn = fx.create_effect("video_noise_removal")
    dn.configure({"strength": 1.0})
    np.testing.assert_array_equal(dn.process(f, hub.context(f)), 255 - f)
    hub.set_maxine(None)
    hub.context(f)          # the old engine is closed here, between frames
    assert mv._fx == {}


def _composite(f, m, bg):
    m = m.astype(np.float64)[..., None]
    return np.floor((f * m + np.asarray(bg, np.float64) * (255 - m)) / 255 + 0.5).astype(np.uint8)


def test_nvidia_compositing_replaces_and_removes_the_background(vfx_runtime, tmp_path):
    import cv2
    from openbroadcast.nvidia.vfx import MaxineVideo
    from openbroadcast.video import effects as fx
    from openbroadcast.video.vision import VisionHub
    mv = MaxineVideo(vfx_runtime)
    f, bg = _frame(), _frame(seed=9)
    soft = np.linspace(0, 1, f.shape[1], dtype=np.float32)[None, :].repeat(f.shape[0], 0)
    m8 = np.clip(soft * 255 + 0.5, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(mv.composite(f, soft, bg), _composite(f, m8, bg))
    np.testing.assert_array_equal(mv.remove(f, soft, (64, 177, 0)), _composite(f, m8, (64, 177, 0)))
    np.testing.assert_array_equal(mv.remove(f, m8, (1, 2, 3)), _composite(f, m8, (1, 2, 3)))
    # the camera effects use it with NVIDIA's matte when the NVIDIA engine is on
    hub = VisionHub()
    hub.set_maxine(mv)
    matte = (f[..., 1] > 100).astype(np.uint8) * 255
    cv2.imwrite(str(tmp_path / "bg.png"), bg)
    rep = fx.create_effect("background_replace")
    rep.configure({"imagePath": str(tmp_path / "bg.png"), "mode": "quality"})
    np.testing.assert_array_equal(rep.process(f, hub.context(f)), _composite(f, matte, bg))
    rem = fx.create_effect("background_remove")
    rem.configure({"fillColor": "#00b140"})
    ctx = hub.context(f)
    np.testing.assert_array_equal(rem.process(f, ctx), _composite(f, matte, (64, 177, 0)))
    assert ctx.alpha is not None
    mv.close()
    assert mv._comp is None


def test_vfx_command_line_matches_its_own_output(vfx_runtime, tmp_path):
    import json
    import sys
    from openbroadcast.nvidia.vfx import _read_ppm, _write_pnm, harness_mask
    f = _frame(30, 40, 7)
    src = tmp_path / "in.ppm"
    _write_pnm(src, f)
    np.testing.assert_array_equal(_read_ppm(src), f)
    root = Path(__file__).resolve().parents[1]
    base = [sys.executable, "-m", "openbroadcast.nvidia.vfx", "--runtime", str(vfx_runtime), "--input", str(src)]
    for effect, out, extra in (("GreenScreen", "m.pgm", ["--mode", "0"]), ("BackgroundBlur", "b.ppm", ["--strength", "0.5"]),
                               ("Denoising", "d.ppm", ["--strength", "1"])):
        r = subprocess.run(base + ["--effect", effect, "--out", str(tmp_path / out)] + extra,
                           capture_output=True, text=True, cwd=root)
        assert json.loads(r.stdout.strip().splitlines()[-1])["status"] == "ok", r.stdout + r.stderr
        r2 = subprocess.run(base + ["--effect", effect, "--out", str(tmp_path / ("2" + out)),
                                    "--compare", str(tmp_path / out)] + extra, capture_output=True, text=True, cwd=root)
        assert json.loads(r2.stdout.strip().splitlines()[-1])["compare"]["identical"] is True
    from openbroadcast.nvidia.vfx import HARNESS_COLOR, harness_background
    for effect, out, bgr in (("Composite", "c.ppm", harness_background(40, 30)), ("Remove", "r.ppm", HARNESS_COLOR)):
        r = subprocess.run(base + ["--effect", effect, "--out", str(tmp_path / out), "--mode", "0"],
                           capture_output=True, text=True, cwd=root)
        assert json.loads(r.stdout.strip().splitlines()[-1])["status"] == "ok", r.stdout + r.stderr
        matte = (f[..., 1] > 100).astype(np.uint8) * 255
        np.testing.assert_array_equal(_read_ppm(tmp_path / out), _composite(f, matte, bgr))
    blur = _read_ppm(tmp_path / "b.ppm")
    np.testing.assert_array_equal(blur, np.where(harness_mask(40, 30)[..., None] > 127, f, 0))
    np.testing.assert_array_equal(_read_ppm(tmp_path / "d.ppm"), 255 - f)


# -- AR -----------------------------------------------------------------------------------------
AR_STUB = VFX_STUB.split("typedef struct { char name[32]")[0] + r"""
typedef struct { float x, y, width, height; } Rect;
typedef struct { Rect *boxes; unsigned char num_boxes, max_boxes; } BBoxes;
typedef struct { char name[32]; int has_dir, loaded, temporal, w, h; Img *src, *dst; BBoxes *bb;
                 float *gaze; void *points; } Ar;
int NvAR_Create(const char *n, void **h) {
  if (strcmp(n, "FaceBoxDetection") && strcmp(n, "GazeRedirection")) return 1;
  Ar *a = calloc(1, sizeof(Ar)); strncpy(a->name, n, 31); *h = a; return 0; }
int NvAR_Destroy(void *h) { free(h); return 0; }
int NvAR_SetString(void *h, const char *p, const char *v) { (void)v;
  if (strcmp(p, "NvAR_Parameter_Config_ModelDir")) return 1; ((Ar *)h)->has_dir = 1; return 0; }
int NvAR_SetCudaStream(void *h, const char *p, void *s) { (void)h; (void)s; return strcmp(p, "NvAR_Parameter_Config_CUDAStream") != 0; }
int NvAR_SetU32(void *h, const char *p, unsigned v) { Ar *a = h;
  if (!strcmp(p, "NvAR_Parameter_Config_Temporal")) { a->temporal = v; return 0; }
  if (!strcmp(a->name, "GazeRedirection") && (!strcmp(p, "NvAR_Parameter_Config_Landmarks_Size") ||
      !strcmp(p, "NvAR_Parameter_Config_GazeRedirect"))) return 0;
  return 1; }
int NvAR_SetS32(void *h, const char *p, int v) { Ar *a = h;
  if (!strcmp(p, "NvAR_Parameter_Input_Width")) a->w = v; else if (!strcmp(p, "NvAR_Parameter_Input_Height")) a->h = v; else return 1;
  return 0; }
int NvAR_GetU32(void *h, const char *p, unsigned *v) { (void)h; if (strcmp(p, "NvAR_Parameter_Config_Landmarks_Size")) return 1; *v = 126; return 0; }
int NvAR_SetObject(void *h, const char *p, void *ptr, unsigned long size) { Ar *a = h;
  if (!strcmp(p, "NvAR_Parameter_Input_Image")) { if (size != sizeof(Img) || !a->loaded) return 1; a->src = ptr; }
  else if (!strcmp(p, "NvAR_Parameter_Output_Image")) { if (size != sizeof(Img)) return 1; a->dst = ptr; }
  else if (!strcmp(p, "NvAR_Parameter_Output_BoundingBoxes")) { if (size != sizeof(BBoxes)) return 1; a->bb = ptr; }
  else if (!strcmp(p, "NvAR_Parameter_Output_Landmarks")) a->points = ptr;
  else if (strcmp(p, "NvAR_Parameter_Output_HeadPose")) return 1;
  return 0; }
int NvAR_SetF32Array(void *h, const char *p, float *v, int n) { Ar *a = h;
  if (!strcmp(p, "NvAR_Parameter_Output_OutputGazeVector") && n == 2) a->gaze = v;
  else if (strcmp(p, "NvAR_Parameter_Output_LandmarksConfidence") && strcmp(p, "NvAR_Parameter_Output_OutputHeadTranslation")) return 1;
  return 0; }
int NvAR_Load(void *h) { Ar *a = h; if (!a->has_dir) return 1; a->loaded = 1; return 0; }
int NvAR_CudaStreamCreate(void **s) { *s = (void *)1; return 0; }
int NvAR_CudaStreamDestroy(void *s) { (void)s; return 0; }
int NvAR_Run(void *h) { Ar *a = h; Img *s = a->src;
  if (!s || !a->bb) return 1;
  a->bb->num_boxes = 1; a->bb->boxes[0].x = 4; a->bb->boxes[0].y = 3; a->bb->boxes[0].width = 12; a->bb->boxes[0].height = 16;
  if (!strcmp(a->name, "GazeRedirection")) {
    if (!a->dst || !a->gaze || !a->points || a->w != (int)s->width || a->h != (int)s->height) return 1;
    for (unsigned y = 0; y < s->height; ++y) for (unsigned x = 0; x < s->width; ++x)
      for (int c = 0; c < 3; ++c) put(a->dst, x, y, c, get(s, x, y, 2 - c));
    a->gaze[0] = 0.1f; a->gaze[1] = -0.2f; }
  return 0; }
"""


@pytest.fixture(scope="module")
def ar_runtime(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    d = _private("ar-runtime")
    (d / "stub.c").write_text(AR_STUB)
    from openbroadcast.nvidia.ar import NvAR
    for name in NvAR.LIBS:
        subprocess.run([cc, "-shared", "-fPIC", "-O1", "-o", str(d / name), str(d / "stub.c")], check=True)
    (d / "models").mkdir()
    return d


def test_ar_features_marshal_frames(ar_runtime):
    from openbroadcast.nvidia.ar import MaxineAR
    ar = MaxineAR(ar_runtime)
    f = _frame()
    assert ar.face_boxes(f) == [(4.0, 3.0, 12.0, 16.0)]
    np.testing.assert_array_equal(ar.eye_contact(f), f[:, :, ::-1])
    g = _frame(20, 30, 6)
    np.testing.assert_array_equal(ar.eye_contact(g), g[:, :, ::-1])
    ar.close()


def test_ar_engine_feeds_auto_frame_and_eye_contact(ar_runtime):
    from openbroadcast.nvidia import ar_engine
    from openbroadcast.video import effects as fx
    from openbroadcast.video.vision import VisionHub
    assert ar_engine("openbroadcast", str(ar_runtime)) is None
    ar = ar_engine("nvidia", str(ar_runtime))
    hub = VisionHub()
    hub.set_maxine_ar(ar)
    f = _frame(72, 128)
    ec = fx.create_effect("eye_contact")
    np.testing.assert_array_equal(ec.process(f, hub.context(f)), f[:, :, ::-1])
    af = fx.create_effect("auto_frame")
    af.configure({"zoom": 1.0})
    af.process(f, hub.context(f))
    # the crop follows NVIDIA's box (4, 3, 12, 16): centred on it horizontally
    x0, y0, cw, ch = af.last_rect
    assert abs((x0 + cw / 2) - 10.0) < 1e-3 or x0 == 0.0
    assert af.state is not None and abs(af.state[0] - 10.0) < 1e-3
    hub.set_maxine_ar(None)
    hub.context(f)
    assert ar._f == {}


def test_ar_command_line_compares_with_a_reference(ar_runtime, tmp_path):
    import json
    import sys
    from openbroadcast.nvidia.vfx import _read_ppm, _write_pnm
    f = _frame(30, 40, 8)
    src = tmp_path / "in.ppm"
    _write_pnm(src, f)
    root = Path(__file__).resolve().parents[1]
    base = [sys.executable, "-m", "openbroadcast.nvidia.ar", "--runtime", str(ar_runtime), "--input", str(src)]
    (tmp_path / "ref.json").write_text(json.dumps({"boxes": [[4.0, 3.0, 12.0, 16.0]]}))
    r = subprocess.run(base + ["--feature", "FaceBoxDetection", "--out", str(tmp_path / "b.json"),
                               "--compare", str(tmp_path / "ref.json")], capture_output=True, text=True, cwd=root)
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    assert rec["status"] == "ok" and rec["compare"]["identical"] is True, r.stdout + r.stderr
    _write_pnm(tmp_path / "ref.ppm", f[:, :, ::-1].copy())
    r = subprocess.run(base + ["--feature", "GazeRedirection", "--out", str(tmp_path / "g.ppm"),
                               "--compare", str(tmp_path / "ref.ppm")], capture_output=True, text=True, cwd=root)
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    assert rec["status"] == "ok" and rec["compare"]["identical"] is True, r.stdout + r.stderr
    np.testing.assert_array_equal(_read_ppm(tmp_path / "g.ppm"), f[:, :, ::-1])


def test_camera_stack_runs_every_stage_and_replays_each_alone(vfx_runtime, ar_runtime, tmp_path, monkeypatch):
    import json
    import sys
    from openbroadcast.nvidia.stack import camera_stack
    from openbroadcast.nvidia.vfx import HARNESS_COLOR, _read_ppm, _write_pnm, harness_background
    f = _frame(24, 32, 3)
    res, last = camera_stack(vfx_runtime, ar_runtime, f, 4, "replace")
    assert res["stages"] == ["denoise", "eye_contact", "matte", "background", "auto_frame"]
    assert all(r["identical"] for r in res["replay"].values()), res["replay"]
    assert set(res["timing"]) == set(res["stages"]) and res["frame_ms"]["median"] > 0
    # the stand-ins: denoise inverts, eye contact swaps B and R, the matte thresholds green
    x = (255 - f)[..., ::-1]
    m = (x[..., 1] > 100).astype(np.uint8) * 255
    np.testing.assert_array_equal(last, _composite(x, m, harness_background(32, 24)))
    res, last = camera_stack(vfx_runtime, None, f, 2, "remove")
    assert res["stages"] == ["denoise", "matte", "background"]
    m = ((255 - f)[..., 1] > 100).astype(np.uint8) * 255
    np.testing.assert_array_equal(last, _composite(255 - f, m, HARNESS_COLOR))
    # a stage disturbed by the others is caught by its replay alone, and fails the command
    monkeypatch.setenv("STUB_INTERFERE", "1")
    res, _ = camera_stack(vfx_runtime, None, f, 3, "blur")
    assert not res["replay"]["denoise"]["identical"] and res["replay"]["matte"]["identical"]
    src = tmp_path / "in.ppm"
    _write_pnm(src, f)
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "-m", "openbroadcast.nvidia.stack", "camera", "--vfx", str(vfx_runtime),
           "--ar", str(ar_runtime), "--input", str(src), "--frames", "3", "--out", str(tmp_path / "o.ppm")]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root)
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 1 and out["status"] == "differs" and not out["replay"]["denoise"]["identical"]
    monkeypatch.delenv("STUB_INTERFERE")
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root)
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0 and out["status"] == "ok", r.stdout + r.stderr
    assert _read_ppm(tmp_path / "o.ppm").shape == f.shape


def test_audio_stack_runs_both_routes_together(runtime, tmp_path):
    import json
    import sys
    from openbroadcast.nvidia.afx import _write_wav
    from openbroadcast.nvidia.stack import audio_stack
    rng = np.random.default_rng(1)
    mic, spk = rng.standard_normal(4800).astype(np.float32) * 0.1, rng.standard_normal(5000).astype(np.float32) * 0.1
    res, outs = audio_stack(runtime, mic, spk)
    assert res["hops"] == 10 and set(res["replay"]) == {"microphone", "speaker"}
    assert all(r["identical"] for r in res["replay"].values())
    np.testing.assert_array_equal(outs["microphone"], mic)       # the stand-in passes audio through
    np.testing.assert_array_equal(outs["speaker"], spk[:4800])
    _write_wav(tmp_path / "in.wav", mic, 48000)
    r = subprocess.run([sys.executable, "-m", "openbroadcast.nvidia.stack", "audio", "--afx", str(runtime),
                        "--input", str(tmp_path / "in.wav")], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0 and out["status"] == "ok" and out["hops"] == 10, r.stdout + r.stderr


def test_a_failing_nvidia_effect_is_replaced_and_says_why(monkeypatch):
    """NVIDIA's runtime failing mid-stream: OpenBroadcast's model takes over that effect, the route
    keeps producing audio, and the effect reports the fallback with its reason."""
    import numpy as np
    from openbroadcast.audio import effects

    class _Broken:
        backend = "nvidia-maxine"
        effect_id = "noise_removal"
        model_name = "denoiser_48k"
        latency = 0
        closed = False

        def configure(self, params):
            self.params = dict(params)

        def process(self, x):
            raise RuntimeError("cudaErrorLaunchFailure")

        def reset(self):
            pass

        def close(self):
            _Broken.closed = True

    monkeypatch.setattr(effects, "_open_effect", lambda eid, dl: _Open(eid))
    chain = effects.AudioChain("microphone", allow_download=False)
    broken = _Broken()
    broken.configure({"strength": 0.5})
    chain._effects["noise_removal"] = broken
    chain._active = [broken]
    x = np.ones(480, np.float32)
    assert np.array_equal(chain.process(x), x)
    info = chain.backend_info()["noise_removal"]
    assert info["engine"] == "openbroadcast"
    assert "NVIDIA call failed" in info["fallback"] and "cudaErrorLaunchFailure" in info["fallback"]
    assert _Broken.closed and not any(isinstance(e, _Broken) for e in chain._active)


def test_video_effects_report_the_engine_of_their_last_frame():
    import numpy as np
    from openbroadcast.core import engines
    from openbroadcast.video import effects as fx
    from openbroadcast.video.vision import VisionHub

    hub = VisionHub()
    frame = np.zeros((48, 64, 3), np.uint8)
    dn = fx.create_effect("video_noise_removal")
    dn.configure({"strength": 0.5})
    # OpenBroadcast's engine chosen: no fallback to report
    assert dn.engine_info(hub) == engines.info(engines.OPEN, dn.open_detail)
    # NVIDIA's chosen but not loadable: OpenBroadcast's runs, and says why
    hub.nvidia_requested, hub.maxine_unavailable = True, "no NVIDIA Video Effects folder is set"
    dn.process(frame, hub.context(frame))
    assert dn.engine_info(hub)["engine"] == engines.OPEN
    assert dn.engine_info(hub)["fallback"] == "no NVIDIA Video Effects folder is set"

    class _Maxine:
        fail = False

        def denoise(self, f, s):
            if self.fail:
                raise RuntimeError("NVCV_ERR_CUDA")
            return f

        def close(self):
            pass

    m = _Maxine()
    hub.set_maxine(m)
    dn.process(frame, hub.context(frame))
    assert dn.engine_info(hub) == engines.info(engines.NVIDIA, "Denoising")
    m.fail = True
    dn.process(frame, hub.context(frame))
    info = dn.engine_info(hub)
    assert info["engine"] == engines.OPEN and "NVCV_ERR_CUDA" in info["fallback"]
    # an effect NVIDIA has no runtime model for never claims NVIDIA, and says so when it is chosen
    kl = fx.create_effect("virtual_key_light")
    assert kl.engine_info(hub)["engine"] == engines.OPEN
    assert "no runtime model" in kl.engine_info(hub)["fallback"]
    sr = fx.create_effect("video_super_resolution")              # NVIDIA SuperRes is connected now
    assert sr.nvidia_none is None and "no runtime model" not in (sr.engine_info(hub)["fallback"] or "")


def test_engine_text_never_calls_a_fallback_nvidia():
    from openbroadcast.core import engines
    text, kind = engines.describe(engines.info(engines.OPEN, "DeepFilterNet3", "no folder set"))
    assert kind == "fallback" and "NVIDIA Maxine" not in text and "no folder set" in text
    text, kind = engines.describe(engines.info(engines.NVIDIA, "denoiser_48k"))
    assert kind == "nvidia" and "NVIDIA Maxine" in text



def test_nvidia_superres_upscales_at_a_supported_factor(vfx_runtime):
    """SuperRes reads a frame and writes a larger one (f32 planar, no state object), at the
    factors NVIDIA's model supports; other factors are refused."""
    from openbroadcast.nvidia.vfx import MaxineVideo, NvVFXError
    mv = MaxineVideo(vfx_runtime)
    f = _frame(30, 40)
    up = mv.superres(f, 2.0, mode=0)
    assert up.shape == (60, 80, 3)
    np.testing.assert_array_equal(up[::2, ::2], f)
    red = mv.superres(f, 2.0, mode=1)
    assert np.array_equal(red[..., :2], up[..., :2]) and (red[..., 2].astype(int) - up[..., 2] <= 1).all()
    assert mv.superres(f, 1.5).shape == (45, 60, 3)
    with pytest.raises(NvVFXError, match="does not support"):
        mv.superres(f, 2.5)
    mv.close()


def test_video_super_resolution_uses_nvidia_superres(vfx_runtime):
    """The camera's super resolution effect runs NVIDIA's SuperRes at the supported factor that
    reaches the requested size, and says when OpenBroadcast resized its result."""
    from openbroadcast.core import engines
    from openbroadcast.nvidia.vfx import MaxineVideo
    from openbroadcast.video.pipeline import EffectRunner
    runner = EffectRunner(realtime=True)
    runner.hub.nvidia_requested = True
    runner.hub.maxine = MaxineVideo(vfx_runtime)
    runner.update({"video_super_resolution": {"outputHeight": 72, "mode": "quality"}})
    out, _ = runner.process(_frame(36, 64))
    info = runner.engine_info()["video_super_resolution"]
    # (the card says the sizes: on a camera's preview a picture twice the size looks like the one before)
    assert out.shape[:2] == (72, 128) and info["engine"] == engines.NVIDIA
    assert info["detail"] == "SuperRes x2: 64x36 to 128x72"
    runner.update({"video_super_resolution": {"outputHeight": 60, "mode": "quality"}})
    out, _ = runner.process(_frame(36, 64))
    info = runner.engine_info()["video_super_resolution"]
    assert out.shape[0] == 60 and "x2" in info["detail"] and "resized" in info["detail"]
    runner.hub.maxine.close()


def test_a_chain_on_the_gpu_matches_the_effects_one_by_one(vfx_runtime):
    """chain() keeps the frame in GPU memory between NVIDIA's effects (one upload, one download)
    and must give exactly what running them one at a time through host memory gives."""
    from openbroadcast.nvidia.vfx import MaxineVideo, NvVFXError
    mv = MaxineVideo(vfx_runtime)
    f = _frame(36, 64, 9)
    d = mv.denoise(f, 1.0)
    m = mv.matte(d)
    out, matte = mv.chain(f, [("denoise", {"strength": 1.0}), ("matte", {"mode": 0}), ("blur", {"strength": 0.5})],
                          want_matte=True)
    np.testing.assert_array_equal(out, mv.blur(d, m, 0.5))
    np.testing.assert_array_equal(matte, m)
    # the same matte as NVIDIA's effect made it, a byte a pixel, with no float copy
    _, raw = mv.chain(f, [("denoise", {"strength": 1.0}), ("matte", {"mode": 0}), ("blur", {"strength": 0.5})],
                      want_matte=True, matte_u8=True)
    assert raw.dtype == np.uint8
    np.testing.assert_array_equal(raw.astype(np.float32) / 255.0, m)
    bg = _frame(36, 64, 11)
    out, _ = mv.chain(f, [("matte", {"mode": 0}), ("composite", {})], background=bg)
    np.testing.assert_array_equal(out, mv.composite(f, mv.matte(f), bg))
    out, _ = mv.chain(f, [("matte", {"mode": 0}), ("remove", {"color": (0, 255, 0)}), ("superres", {"scale": 2.0})])
    np.testing.assert_array_equal(out, mv.superres(mv.remove(f, mv.matte(f), (0, 255, 0)), 2.0))
    with pytest.raises(NvVFXError, match="needs a matte"):
        mv.chain(f, [("blur", {"strength": 0.5})])
    with pytest.raises(NvVFXError, match="last step"):
        mv.chain(f, [("superres", {"scale": 2.0}), ("denoise", {})])
    mv.close()


def test_the_camera_pipeline_chains_consecutive_nvidia_effects(vfx_runtime):
    """Video noise removal then background blur run as one GPU pass (MaxineVideo.chain) when both
    are on: the output equals running them one at a time, and both report NVIDIA and the pass."""
    from openbroadcast.core import engines
    from openbroadcast.nvidia.vfx import MaxineVideo
    from openbroadcast.video.pipeline import EffectRunner
    mv = MaxineVideo(vfx_runtime)
    calls = []
    real_chain = mv.chain
    mv.chain = lambda *a, **k: calls.append(a[1]) or real_chain(*a, **k)
    runner = EffectRunner(realtime=True)
    runner.hub.nvidia_requested = True
    runner.hub.maxine = mv
    runner.update({"video_noise_removal": {"strength": 0.8}, "background_blur": {"strength": 0.5, "mode": "quality"}})
    f = _frame(36, 64, 3)
    out, _ = runner.process(f.copy())
    assert len(calls) == 1 and [op for op, _ in calls[0]] == ["denoise", "matte", "blur"]
    d = mv.denoise(f, 0.8)
    np.testing.assert_array_equal(out, mv.blur(d, mv.matte(d), 0.5))
    info = runner.engine_info()
    assert all(v["engine"] == engines.NVIDIA and "one GPU pass" in v["detail"] for v in info.values()), info
    mv.chain = real_chain
    mv.close()


def test_a_failing_chain_falls_back_to_one_effect_at_a_time():
    from openbroadcast.core import engines
    from openbroadcast.video.pipeline import EffectRunner

    class Maxine:
        def chain(self, *a, **k):
            raise RuntimeError("chain broke")

        def denoise(self, f, s):
            return f

        def matte(self, f, mode=0):
            return np.ones(f.shape[:2], np.float32)

        def blur(self, f, m, s):
            return f

        def close(self):
            pass
    runner = EffectRunner(realtime=True)
    runner.hub.nvidia_requested = True
    runner.hub.maxine = Maxine()
    runner.update({"video_noise_removal": {"strength": 0.8}, "background_blur": {"strength": 0.5}})
    runner.process(np.zeros((36, 64, 3), np.uint8))
    info = runner.engine_info()
    assert info["video_noise_removal"]["detail"] == "Denoising"          # ran on its own, still NVIDIA
    assert info["background_blur"]["engine"] == engines.NVIDIA


def test_the_matte_stays_on_the_gpu_for_the_calls_that_follow(vfx_runtime):
    """matte_u8 gives the matte as GreenScreen made it and keeps it in GPU memory. blur, composite,
    remove and a chain's kept matte step given that very array, or its tag, take it from there
    with no upload, and give what the uploaded matte gives. A matte that is not held any more is
    refused by name (MatteGone): another frame's matte is never used in its place."""
    from openbroadcast.core import engines
    from openbroadcast.nvidia.vfx import MatteGone, MaxineVideo
    mv = MaxineVideo(vfx_runtime)
    f = _frame(36, 64, 9)
    relit = (f // 2 + 60).astype(np.uint8)          # what an effect made of the frame after its matte
    m8 = mv.matte_u8(f)
    assert m8.dtype == np.uint8
    np.testing.assert_array_equal(m8, np.where(f[..., 1] > 100, 255, 0))
    np.testing.assert_array_equal(mv.matte(f), m8.astype(np.float32) / 255.0)
    other = mv.matte_u8(relit)
    assert not np.array_equal(other, m8)            # (the two frames have different mattes)

    def uploads() -> int:
        return mv.clock.get("upload", [0])[0]
    m8 = mv.matte_u8(f)
    want = np.where(m8[..., None] > 127, relit, 0)  # the stand-in's blur of the later frame through f's matte
    n = uploads()
    np.testing.assert_array_equal(mv.blur(relit, m8, 0.5), want)
    assert uploads() - n == 1                       # the frame: the matte was on the GPU
    bg = _frame(36, 64, 11)
    n = uploads()
    np.testing.assert_array_equal(mv.composite(relit, m8, bg), mv.composite(relit, m8.copy(), bg))
    np.testing.assert_array_equal(mv.remove(relit, m8, (0, 255, 0)), mv.remove(relit, m8.copy(), (0, 255, 0)))
    assert uploads() - n == (2 + 3) + (2 + 2)       # frame and picture, then with the matte; frame
    #                                                 and colour, then frame and matte (colour kept)
    n = uploads()
    np.testing.assert_array_equal(mv.blur(relit, m8.copy(), 0.5), want)
    assert uploads() - n == 2                       # an array that is not the kept one is uploaded
    # a chain takes the kept matte in place of running GreenScreen on the frame it is given
    runs = mv.clock["GreenScreen"][0]
    out, m = mv.chain(relit, [("matte", {"mode": 0, "kept": True}), ("blur", {"strength": 0.5})],
                      want_matte=True, matte=m8)
    np.testing.assert_array_equal(out, want)
    assert m is None and mv.clock["GreenScreen"][0] == runs
    fresh, _ = mv.chain(relit, [("matte", {"mode": 0}), ("blur", {"strength": 0.5})])
    assert not np.array_equal(fresh, want)          # (GreenScreen on the later frame gives another matte)
    # ... and that chain's GreenScreen replaced the kept matte: it is refused, not used
    with pytest.raises(MatteGone):
        mv.chain(relit, [("matte", {"mode": 0, "kept": True}), ("blur", {"strength": 0.5})], matte=m8)
    np.testing.assert_array_equal(mv.blur(relit, m8, 0.5), want)        # the array itself still works: uploaded
    # by tag, as the worker's callers name it
    mv.matte_u8(f, tag=7)
    np.testing.assert_array_equal(mv.blur(relit, None, 0.5, kept=7), want)
    np.testing.assert_array_equal(mv.chain(relit, [("matte", {"kept": 7}), ("blur", {"strength": 0.5})])[0], want)
    with pytest.raises(MatteGone):
        mv.blur(relit, None, 0.5, kept=8)
    mv.matte_u8(relit, tag=8)
    with pytest.raises(engines.MatteGone):
        mv.blur(relit, None, 0.5, kept=7)
    with pytest.raises(MatteGone):
        mv.remove(relit, None, (0, 0, 0), kept=7)
    mv.matte(relit)                                 # the float matte runs GreenScreen too
    with pytest.raises(MatteGone):
        mv.composite(relit, None, bg, kept=8)
    # a matte kept at another frame size is not this frame's
    small = _frame(20, 30, 5)
    mv.matte_u8(f, tag=9)
    with pytest.raises(MatteGone):
        mv.blur(small, None, 0.5, kept=9)
    mv.matte_u8(small, tag=10)                      # GreenScreen at the new size closes the old one
    with pytest.raises(MatteGone):
        mv.blur(f, None, 0.5, kept=9)
    np.testing.assert_array_equal(mv.blur(small, None, 0.5, kept=10),
                                  np.where((small[..., 1] > 100)[..., None], small, 0))
    mv.close()


def test_the_key_light_and_a_background_effect_make_one_matte_a_frame(vfx_runtime, monkeypatch):
    """The key light has the frame's matte made, and changes the frame; the background effect
    after it runs in NVIDIA's runtime with that matte, taken from where the runtime kept it:
    GreenScreen runs once a frame, and the result is the blur of the relit frame through the
    matte of the frame as it was."""
    from openbroadcast.core import engines
    from openbroadcast.nvidia.vfx import MaxineVideo
    from openbroadcast.video.pipeline import EffectRunner
    mv = MaxineVideo(vfx_runtime)

    def runner_for(effects: dict) -> EffectRunner:
        r = EffectRunner(realtime=True)
        monkeypatch.setattr(r.hub, "faces", lambda frame: [])
        r.hub.nvidia_requested = True
        r.hub.maxine = mv
        r.update(effects)
        return r
    f = _frame(72, 128, 3)
    relit, _ = runner_for({"virtual_key_light": {"strength": 1.0}}).process(f.copy())
    assert not np.array_equal(relit, f)
    m8 = mv.matte_u8(f)
    for effect, want in (("background_blur", np.where(m8[..., None] > 127, relit, 0)),
                         ("background_remove", mv.remove(relit, m8.copy(), (0, 0, 0)))):
        runner = runner_for({"virtual_key_light": {"strength": 1.0}, effect: {"strength": 0.5}})
        runs = mv.clock["GreenScreen"][0]
        out, alpha = runner.process(f.copy())
        assert mv.clock["GreenScreen"][0] - runs == 1, effect
        np.testing.assert_array_equal(out, want)
        info = runner.engine_info()
        assert info[effect]["engine"] == engines.NVIDIA and "one GPU pass" in info[effect]["detail"], info
        assert info["virtual_key_light"]["engine"] == engines.OPEN
        if effect == "background_remove":           # the preview's matte is the one that was kept
            np.testing.assert_array_equal(alpha, m8)
    mv.close()


def test_nvidias_matte_is_bytes_until_an_effect_asks_for_floats():
    """The frame context keeps NVIDIA's matte as its runtime made it; the float one (8 MB of a
    1080p frame) is made once, and only when an effect asks for it."""
    from openbroadcast.video.vision import VisionHub
    m8 = np.random.default_rng(2).integers(0, 256, (36, 64), dtype=np.uint8)

    class Maxine:
        calls = 0

        def matte_u8(self, frame, mode=0):
            self.calls += 1
            return m8

        def close(self):
            pass
    hub = VisionHub()
    hub.nvidia_requested, hub.maxine = True, Maxine()
    f = _frame()
    ctx = hub.context(f)
    assert not ctx.has_matte8() and hub.maxine.calls == 0
    assert ctx.matte8() is m8 and ctx.has_matte8() and ctx.mask_from_nvidia
    assert ctx._mask is None                         # nothing converted yet
    got = ctx.mask()
    assert got.dtype == np.float32 and ctx.mask() is got
    np.testing.assert_array_equal(got, m8.astype(np.float32) / 255.0)
    assert hub.maxine.calls == 1
    ctx.rebind(f)                                    # another picture: its own matte
    assert not ctx.has_matte8() and ctx.matte8() is m8 and hub.maxine.calls == 2

    class Older:                                     # an engine with the float matte alone
        def matte(self, frame, mode=0):
            return np.ones(frame.shape[:2], np.float32)

        def close(self):
            pass
    hub.maxine = Older()
    ctx = hub.context(f)
    assert ctx.matte8() is None and not ctx.has_matte8() and ctx.mask().dtype == np.float32
