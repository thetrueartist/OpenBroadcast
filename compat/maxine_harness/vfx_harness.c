/* Drive one NVIDIA Video Effects (VFX SDK 0.7.x) effect through its public C API and report
 * every step. Written for this project against NVIDIA's MIT-licensed headers; it links nothing
 * from NVIDIA at build time and loads NVVideoEffects.dll and NVCVImage.dll from a runtime folder
 * the user installed.
 *
 *   vfx_harness.exe <runtime dir> <effect> [--mode N] [--strength F] [--width W] [--height H]
 *                   [--scale S] [--frames N] [--input image.ppm] [--save out_prefix]
 *                   [--composite 1] [--mask matte.pgm]
 *
 * effect: GreenScreen | BackgroundBlur | Denoising | SuperRes | ArtifactReduction | Upscale
 *
 * --mask matte.pgm (BackgroundBlur): the matte to blur around, the size of the frame: the one a
 * GreenScreen run saved, so that the blur is NVIDIA's own on NVIDIA's own matte. Without it the
 * mask is the synthetic subject's ellipse.
 *
 * --composite 1 (GreenScreen): after segmentation, composite the frame over a background picture
 * (NvCVImage_Composite, background replacement) and over a constant colour
 * (NvCVImage_CompositeOverConstant, background removal) with NVIDIA's own compositing, and check
 * each result against the same composite computed here. Three mattes: a synthetic soft-edged one
 * through NVIDIA's CPU code (which runs anywhere, so it checks this harness's formula) and through
 * the GPU code, and NVIDIA's own matte from the segmentation through the GPU code.
 *
 * Output: one JSON object per line on stdout, {"step": ..., "status": ..., ...}, ending with
 * {"step": "result", ...}. Image formats and parameters follow NVIDIA's own sample apps.
 * Under the mock CUDA driver kernels are not executed, so output statistics mean nothing there;
 * on a GPU (or through ZLUDA) they describe the real result.
 */
#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvCVImage.h"
#include "nvVideoEffects.h"

typedef NvCV_Status (*pCreate)(NvVFX_EffectSelector, NvVFX_Handle *);
typedef void (*pDestroy)(NvVFX_Handle);
typedef NvCV_Status (*pSetString)(NvVFX_Handle, NvVFX_ParameterSelector, const char *);
typedef NvCV_Status (*pSetU32)(NvVFX_Handle, NvVFX_ParameterSelector, unsigned);
typedef NvCV_Status (*pSetF32)(NvVFX_Handle, NvVFX_ParameterSelector, float);
typedef NvCV_Status (*pSetImage)(NvVFX_Handle, NvVFX_ParameterSelector, NvCVImage *);
typedef NvCV_Status (*pSetStream)(NvVFX_Handle, NvVFX_ParameterSelector, CUstream);
typedef NvCV_Status (*pLoad)(NvVFX_Handle);
typedef NvCV_Status (*pRun)(NvVFX_Handle, int);
typedef NvCV_Status (*pStreamCreate)(CUstream *);
typedef NvCV_Status (*pStreamSync)(CUstream);
typedef NvCV_Status (*pGetVersion)(unsigned *);
typedef NvCV_Status (*pAlloc)(NvCVImage *, unsigned, unsigned, NvCVImage_PixelFormat,
                              NvCVImage_ComponentType, unsigned, unsigned, unsigned);
typedef void (*pDealloc)(NvCVImage *);
typedef NvCV_Status (*pTransfer)(const NvCVImage *, NvCVImage *, float, CUstream, NvCVImage *);
typedef const char *(*pErrStr)(NvCV_Status);
typedef NvCV_Status (*pComposite)(const NvCVImage *, const NvCVImage *, const NvCVImage *, NvCVImage *, CUstream);
typedef NvCV_Status (*pCompositeConst)(const NvCVImage *, const NvCVImage *, const void *, NvCVImage *, CUstream);
typedef NvCV_Status (*pAllocState)(NvVFX_Handle, NvVFX_StateObjectHandle *);
typedef NvCV_Status (*pDeallocState)(NvVFX_Handle, NvVFX_StateObjectHandle);
typedef NvCV_Status (*pSetStateArray)(NvVFX_Handle, NvVFX_ParameterSelector, NvVFX_StateObjectHandle *);

static struct {
  pCreate create; pDestroy destroy; pSetString setString; pSetU32 setU32; pSetF32 setF32;
  pSetImage setImage; pSetStream setStream; pLoad load; pRun run; pStreamCreate streamCreate;
  pStreamSync streamSync; pGetVersion getVersion; pAlloc alloc; pDealloc dealloc;
  pTransfer transfer; pErrStr errStr; pComposite composite; pCompositeConst compositeConst;
  pAllocState allocState; pDeallocState deallocState; pSetStateArray setStateArray;
} F;

static double now_ms(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
}

static int g_failed = 0;

static NvCV_Status step(const char *name, NvCV_Status st, double ms) {
  const char *msg = F.errStr ? F.errStr(st) : "";
  printf("{\"step\": \"%s\", \"status\": %d, \"ok\": %s, \"error\": \"%s\"", name, (int)st,
         st == NVCV_SUCCESS ? "true" : "false", msg ? msg : "");
  if (ms >= 0) printf(", \"ms\": %.3f", ms);
  printf("}\n");
  fflush(stdout);
  if (st != NVCV_SUCCESS) g_failed = 1;
  return st;
}

#define STEP(name, call) do { double t0 = now_ms(); NvCV_Status s_ = (call); \
  if (step(name, s_, now_ms() - t0) != NVCV_SUCCESS) goto done; } while (0)

static FARPROC need(HMODULE m, const char *name) {
  FARPROC p = GetProcAddress(m, name);
  if (!p) {
    printf("{\"step\": \"resolve %s\", \"ok\": false}\n", name);
    exit(2);
  }
  return p;
}

/* A test picture: a soft-edged ellipse ("subject") over a gradient ("background"), BGR u8. */
static void synth(unsigned char *px, unsigned w, unsigned h, int pitch) {
  for (unsigned y = 0; y < h; ++y) {
    for (unsigned x = 0; x < w; ++x) {
      double dx = ((double)x - w * 0.5) / (w * 0.22), dy = ((double)y - h * 0.55) / (h * 0.38);
      double inside = dx * dx + dy * dy < 1.0 ? 1.0 : 0.0;
      unsigned char *p = px + y * pitch + 3 * x;
      p[0] = (unsigned char)(inside ? 90 : (40 + 150 * x / w));
      p[1] = (unsigned char)(inside ? 120 : (60 + 120 * y / h));
      p[2] = (unsigned char)(inside ? 200 : 80);
    }
  }
}

static int load_ppm(const char *path, unsigned char **px, unsigned *w, unsigned *h) {
  FILE *f = fopen(path, "rb");
  if (!f) return 0;
  int maxv = 0;
  if (fscanf(f, "P6 %u %u %d", w, h, &maxv) != 3 || maxv != 255) { fclose(f); return 0; }
  fgetc(f);
  *px = (unsigned char *)malloc((size_t)(*w) * (*h) * 3);
  size_t n = fread(*px, 1, (size_t)(*w) * (*h) * 3, f);
  fclose(f);
  /* PPM is RGB; the harness works in BGR like NVIDIA's samples */
  for (size_t i = 0; i < (size_t)(*w) * (*h); ++i) {
    unsigned char t = (*px)[3 * i]; (*px)[3 * i] = (*px)[3 * i + 2]; (*px)[3 * i + 2] = t;
  }
  return n == (size_t)(*w) * (*h) * 3;
}

/* A binary PGM (P5, 8 bit) of exactly w x h into rows of `pitch` bytes. */
static int load_pgm(const char *path, unsigned char *px, size_t pitch, unsigned w, unsigned h) {
  FILE *f = fopen(path, "rb");
  if (!f) return 0;
  unsigned pw = 0, ph = 0;
  int maxv = 0, ok = fscanf(f, "P5 %u %u %d", &pw, &ph, &maxv) == 3 && pw == w && ph == h && maxv == 255;
  if (ok) fgetc(f);
  for (unsigned y = 0; ok && y < h; ++y) ok = fread(px + (size_t)y * pitch, 1, w, f) == w;
  fclose(f);
  return ok;
}

/* Statistics of a CPU image: mean, min, max, count of NaN, over all components. */
static void stats(const NvCVImage *im, const char *name, const char *save) {
  double sum = 0, mn = 1e300, mx = -1e300;
  long long n = 0, nans = 0;
  unsigned comps = im->numComponents;
  for (unsigned y = 0; y < im->height; ++y) {
    const unsigned char *row = (const unsigned char *)im->pixels + (size_t)y * im->pitch;
    for (unsigned x = 0; x < im->width * comps; ++x) {
      double v = im->componentType == NVCV_F32 ? ((const float *)row)[x] : row[x];
      if (v != v) { ++nans; continue; }
      sum += v; mn = v < mn ? v : mn; mx = v > mx ? v : mx; ++n;
    }
  }
  printf("{\"step\": \"stats %s\", \"ok\": true, \"width\": %u, \"height\": %u, \"components\": %u, "
         "\"mean\": %.6f, \"min\": %.6f, \"max\": %.6f, \"nan\": %lld}\n",
         name, im->width, im->height, comps, n ? sum / n : 0.0, n ? mn : 0.0, n ? mx : 0.0, nans);
  if (save && im->componentType == NVCV_U8 && (comps == 3 || comps == 1)) {
    char path[MAX_PATH];
    snprintf(path, sizeof path, "%s_%s.%s", save, name, comps == 3 ? "ppm" : "pgm");
    FILE *f = fopen(path, "wb");
    if (f) {
      fprintf(f, "P%d\n%u %u\n255\n", comps == 3 ? 6 : 5, im->width, im->height);
      for (unsigned y = 0; y < im->height; ++y) {
        const unsigned char *row = (const unsigned char *)im->pixels + (size_t)y * im->pitch;
        for (unsigned x = 0; x < im->width; ++x) {
          if (comps == 3) { fputc(row[3 * x + 2], f); fputc(row[3 * x + 1], f); fputc(row[3 * x], f); }
          else fputc(row[x], f);
        }
      }
      fclose(f);
    }
  }
}

/* Compare a GPU composite with the same composite computed here from the inputs and NVIDIA's matte:
   out = (fg * m + bg * (255 - m)) / 255 per component, where bg is an image or a constant colour.
   Rounding inside NVIDIA's kernels is not documented, so a difference of up to 2 is accepted.
   "partial" counts soft-edge matte pixels (0 < m < 255): with none, the check says little. */
static void check_composite(const char *name, const NvCVImage *fg, const NvCVImage *bg,
                            const unsigned char *color, const NvCVImage *mat, const NvCVImage *out) {
  if (!out->pixels) return;
  const int tol = 2;
  int maxd = 0;
  long long over = 0, partial = 0, fore = 0;
  for (unsigned y = 0; y < out->height; ++y) {
    const unsigned char *f = (const unsigned char *)fg->pixels + (size_t)y * fg->pitch;
    const unsigned char *m = (const unsigned char *)mat->pixels + (size_t)y * mat->pitch;
    const unsigned char *o = (const unsigned char *)out->pixels + (size_t)y * out->pitch;
    const unsigned char *b = bg ? (const unsigned char *)bg->pixels + (size_t)y * bg->pitch : NULL;
    for (unsigned x = 0; x < out->width; ++x) {
      int a = m[x];
      partial += a > 0 && a < 255;
      fore += a >= 128;
      for (unsigned c = 0; c < 3; ++c) {
        int bv = b ? b[3 * x + c] : color[c];
        double e = (f[3 * x + c] * (double)a + bv * (double)(255 - a)) / 255.0;
        int d = abs((int)o[3 * x + c] - (int)lround(e));
        maxd = d > maxd ? d : maxd;
        over += d > tol;
      }
    }
  }
  printf("{\"step\": \"check %s\", \"ok\": true, \"match\": %s, \"max_abs_diff\": %d, "
         "\"over_tolerance\": %lld, \"tolerance\": %d, \"matte_partial\": %lld, \"matte_foreground\": %lld}\n",
         name, over ? "false" : "true", maxd, over, tol, partial, fore);
  fflush(stdout);
}

/* Largest difference between two images of the same size and format (u8 chunky). */
static void check_same(const char *name, const NvCVImage *a, const NvCVImage *b) {
  const int tol = 2;
  int maxd = 0;
  long long over = 0;
  for (unsigned y = 0; y < a->height; ++y) {
    const unsigned char *p = (const unsigned char *)a->pixels + (size_t)y * a->pitch;
    const unsigned char *q = (const unsigned char *)b->pixels + (size_t)y * b->pitch;
    for (unsigned x = 0; x < a->width * a->numComponents; ++x) {
      int d = abs((int)p[x] - (int)q[x]);
      maxd = d > maxd ? d : maxd;
      over += d > tol;
    }
  }
  printf("{\"step\": \"check %s\", \"ok\": true, \"match\": %s, \"max_abs_diff\": %d, "
         "\"over_tolerance\": %lld, \"tolerance\": %d}\n", name, over ? "false" : "true", maxd, over, tol);
  fflush(stdout);
}

/* A matte with a wide soft edge, every value from 0 to 255, around the synthetic subject. */
static void synth_matte(unsigned char *px, unsigned w, unsigned h, int pitch) {
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x) {
      double dx = ((double)x - w * 0.5) / (w * 0.22), dy = ((double)y - h * 0.55) / (h * 0.38);
      double v = 255.0 * (1.3 - sqrt(dx * dx + dy * dy)) / 0.6;
      px[(size_t)y * pitch + x] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
}

/* The background picture for replacement: diagonal stripes, unlike anything in the input. */
static void synth_background(unsigned char *px, unsigned w, unsigned h, int pitch) {
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x) {
      unsigned char *p = px + (size_t)y * pitch + 3 * x;
      int stripe = ((x + y) / 24) & 1;
      p[0] = (unsigned char)(stripe ? 230 : 25);
      p[1] = (unsigned char)(40 + 170 * y / h);
      p[2] = (unsigned char)(200 - 150 * x / w);
    }
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: vfx_harness <runtime dir> <effect> [options]\n");
    return 2;
  }
  const char *rt = argv[1], *effect = argv[2], *input = NULL, *save = NULL, *mask = NULL;
  unsigned mode = 0, w = 640, h = 360, frames = 3;
  float strength = 0.5f, scale = 2.0f;
  int composite = 0;
  for (int i = 3; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--mode")) mode = (unsigned)atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--strength")) strength = (float)atof(argv[i + 1]);
    else if (!strcmp(argv[i], "--width")) w = (unsigned)atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--height")) h = (unsigned)atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--scale")) scale = (float)atof(argv[i + 1]);
    else if (!strcmp(argv[i], "--frames")) frames = (unsigned)atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--input")) input = argv[i + 1];
    else if (!strcmp(argv[i], "--save")) save = argv[i + 1];
    else if (!strcmp(argv[i], "--composite")) composite = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--mask")) mask = argv[i + 1];
  }
  SetDllDirectoryA(rt);
  HMODULE cv = LoadLibraryA("NVCVImage.dll"), vfx = LoadLibraryA("NVVideoEffects.dll");
  printf("{\"step\": \"load NVCVImage.dll\", \"ok\": %s}\n", cv ? "true" : "false");
  printf("{\"step\": \"load NVVideoEffects.dll\", \"ok\": %s, \"win32_error\": %lu}\n",
         vfx ? "true" : "false", vfx ? 0UL : GetLastError());
  if (!cv || !vfx) return 1;
  F.create = (pCreate)need(vfx, "NvVFX_CreateEffect");
  F.destroy = (pDestroy)need(vfx, "NvVFX_DestroyEffect");
  F.setString = (pSetString)need(vfx, "NvVFX_SetString");
  F.setU32 = (pSetU32)need(vfx, "NvVFX_SetU32");
  F.setF32 = (pSetF32)need(vfx, "NvVFX_SetF32");
  F.setImage = (pSetImage)need(vfx, "NvVFX_SetImage");
  F.setStream = (pSetStream)need(vfx, "NvVFX_SetCudaStream");
  F.load = (pLoad)need(vfx, "NvVFX_Load");
  F.run = (pRun)need(vfx, "NvVFX_Run");
  F.streamCreate = (pStreamCreate)need(vfx, "NvVFX_CudaStreamCreate");
  F.streamSync = (pStreamSync)need(vfx, "NvVFX_CudaStreamSynchronize");
  F.getVersion = (pGetVersion)need(vfx, "NvVFX_GetVersion");
  F.alloc = (pAlloc)need(cv, "NvCVImage_Alloc");
  F.dealloc = (pDealloc)need(cv, "NvCVImage_Dealloc");
  F.transfer = (pTransfer)need(cv, "NvCVImage_Transfer");
  F.errStr = (pErrStr)need(cv, "NvCV_GetErrorStringFromCode");
  F.composite = (pComposite)need(cv, "NvCVImage_Composite");
  F.compositeConst = (pCompositeConst)need(cv, "NvCVImage_CompositeOverConstant");
  F.allocState = (pAllocState)need(vfx, "NvVFX_AllocateState");
  F.deallocState = (pDeallocState)need(vfx, "NvVFX_DeallocateState");
  F.setStateArray = (pSetStateArray)need(vfx, "NvVFX_SetStateObjectHandleArray");

  unsigned version = 0;
  F.getVersion(&version);
  printf("{\"step\": \"version\", \"ok\": true, \"version\": \"%u.%u.%u.%u\"}\n", version >> 24,
         (version >> 16) & 255, (version >> 8) & 255, version & 255);

  unsigned char *picture = NULL;
  if (input && !load_ppm(input, &picture, &w, &h)) {
    printf("{\"step\": \"read input %s\", \"ok\": false}\n", input);
    return 1;
  }
  int is_sr = !strcmp(effect, "SuperRes") || !strcmp(effect, "Upscale");
  unsigned ow = is_sr ? (unsigned)lroundf(w * scale) : w, oh = is_sr ? (unsigned)lroundf(h * scale) : h;

  NvCVImage srcCpu, srcGpu, maskGpu, dstGpu, dstCpu, tmp, bgCpu, bgGpu, compGpu, compCpu, colorCpu, colorGpu;
  NvCVImage softCpu, softGpu, refCpu;
  memset(&srcCpu, 0, sizeof srcCpu); memset(&srcGpu, 0, sizeof srcGpu);
  memset(&maskGpu, 0, sizeof maskGpu); memset(&dstGpu, 0, sizeof dstGpu);
  memset(&dstCpu, 0, sizeof dstCpu); memset(&tmp, 0, sizeof tmp);
  memset(&bgCpu, 0, sizeof bgCpu); memset(&bgGpu, 0, sizeof bgGpu);
  memset(&compGpu, 0, sizeof compGpu); memset(&compCpu, 0, sizeof compCpu);
  memset(&colorCpu, 0, sizeof colorCpu); memset(&colorGpu, 0, sizeof colorGpu);
  memset(&softCpu, 0, sizeof softCpu); memset(&softGpu, 0, sizeof softGpu); memset(&refCpu, 0, sizeof refCpu);
  NvVFX_Handle eff = NULL;
  NvVFX_StateObjectHandle state[1] = {NULL};
  CUstream stream = NULL;
  char modelDir[MAX_PATH];
  snprintf(modelDir, sizeof modelDir, "%s\\models", rt);

  STEP("NvVFX_CudaStreamCreate", F.streamCreate(&stream));
  STEP("NvCVImage_Alloc source (CPU)", F.alloc(&srcCpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
  if (picture) {
    for (unsigned y = 0; y < h; ++y) memcpy((unsigned char *)srcCpu.pixels + (size_t)y * srcCpu.pitch, picture + (size_t)y * w * 3, (size_t)w * 3);
  } else {
    synth((unsigned char *)srcCpu.pixels, w, h, srcCpu.pitch);
  }
  STEP("NvVFX_CreateEffect", F.create(effect, &eff));

  int f32_planar = !strcmp(effect, "Denoising") || !strcmp(effect, "SuperRes") || !strcmp(effect, "ArtifactReduction");
  int upscale = !strcmp(effect, "Upscale");
  if (f32_planar) {
    STEP("alloc GPU source", F.alloc(&srcGpu, w, h, NVCV_BGR, NVCV_F32, NVCV_PLANAR, NVCV_GPU, 1));
    STEP("alloc GPU output", F.alloc(&dstGpu, ow, oh, NVCV_BGR, NVCV_F32, NVCV_PLANAR, NVCV_GPU, 1));
    STEP("alloc CPU output", F.alloc(&dstCpu, ow, oh, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    STEP("upload source", F.transfer(&srcCpu, &srcGpu, 1.0f / 255.0f, stream, &tmp));
  } else if (upscale) {
    STEP("alloc GPU source", F.alloc(&srcGpu, w, h, NVCV_RGBA, NVCV_U8, NVCV_INTERLEAVED, NVCV_GPU, 32));
    STEP("alloc GPU output", F.alloc(&dstGpu, ow, oh, NVCV_RGBA, NVCV_U8, NVCV_INTERLEAVED, NVCV_GPU, 32));
    STEP("alloc CPU output", F.alloc(&dstCpu, ow, oh, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    STEP("upload source", F.transfer(&srcCpu, &srcGpu, 1.0f, stream, &tmp));
  } else if (!strcmp(effect, "GreenScreen")) {
    STEP("alloc GPU source", F.alloc(&srcGpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("alloc GPU output", F.alloc(&dstGpu, w, h, NVCV_A, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("alloc CPU output", F.alloc(&dstCpu, w, h, NVCV_A, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    STEP("upload source", F.transfer(&srcCpu, &srcGpu, 1.0f, stream, &tmp));
  } else if (!strcmp(effect, "BackgroundBlur")) {
    /* the mask a green-screen pass produced (--mask), or the synthetic subject's ellipse */
    NvCVImage maskCpu;
    memset(&maskCpu, 0, sizeof maskCpu);
    STEP("alloc GPU source", F.alloc(&srcGpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("alloc GPU mask", F.alloc(&maskGpu, w, h, NVCV_A, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("alloc GPU output", F.alloc(&dstGpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("alloc CPU output", F.alloc(&dstCpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    STEP("alloc CPU mask", F.alloc(&maskCpu, w, h, NVCV_A, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    for (unsigned y = 0; y < h; ++y)
      for (unsigned x = 0; x < w; ++x) {
        double dx = ((double)x - w * 0.5) / (w * 0.22), dy = ((double)y - h * 0.55) / (h * 0.38);
        ((unsigned char *)maskCpu.pixels)[(size_t)y * maskCpu.pitch + x] = dx * dx + dy * dy < 1.0 ? 255 : 0;
      }
    if (mask) {
      int loaded = load_pgm(mask, (unsigned char *)maskCpu.pixels, (size_t)maskCpu.pitch, w, h);
      printf("{\"step\": \"load mask\", \"ok\": %s}\n", loaded ? "true" : "false");
      if (!loaded) return 2;
    }
    STEP("upload source", F.transfer(&srcCpu, &srcGpu, 1.0f, stream, &tmp));
    STEP("upload mask", F.transfer(&maskCpu, &maskGpu, 1.0f, stream, &tmp));
    F.dealloc(&maskCpu);
  } else {
    printf("{\"step\": \"unknown effect %s\", \"ok\": false}\n", effect);
    return 2;
  }

  if (strcmp(effect, "BackgroundBlur") && !upscale)
    STEP("NvVFX_SetString(ModelDir)", F.setString(eff, NVVFX_MODEL_DIRECTORY, modelDir));
  STEP("NvVFX_SetCudaStream", F.setStream(eff, NVVFX_CUDA_STREAM, stream));
  if (!strcmp(effect, "BackgroundBlur")) {
    STEP("NvVFX_SetImage(SrcImage0)", F.setImage(eff, NVVFX_INPUT_IMAGE_0, &srcGpu));
    STEP("NvVFX_SetImage(SrcImage1 mask)", F.setImage(eff, NVVFX_INPUT_IMAGE_1, &maskGpu));
  } else {
    STEP("NvVFX_SetImage(SrcImage0)", F.setImage(eff, NVVFX_INPUT_IMAGE, &srcGpu));
  }
  STEP("NvVFX_SetImage(DstImage0)", F.setImage(eff, NVVFX_OUTPUT_IMAGE, &dstGpu));
  if (!strcmp(effect, "GreenScreen") || !strcmp(effect, "SuperRes") || !strcmp(effect, "ArtifactReduction"))
    STEP("NvVFX_SetU32(Mode)", F.setU32(eff, NVVFX_MODE, mode));
  if (!strcmp(effect, "Denoising") || !strcmp(effect, "BackgroundBlur") || upscale)
    STEP("NvVFX_SetF32(Strength)", F.setF32(eff, NVVFX_STRENGTH, strength));
  STEP("NvVFX_Load", F.load(eff));
  /* Video noise removal keeps state across frames; the application allocates it after Load
     and hands the effect an array of state handles, one per stream (as NVIDIA's sample does). */
  if (!strcmp(effect, "Denoising")) {
    STEP("NvVFX_AllocateState", F.allocState(eff, &state[0]));
    STEP("NvVFX_SetStateObjectHandleArray(State)", F.setStateArray(eff, NVVFX_STATE, state));
  }
  {
    double best = 1e300, total = 0;
    for (unsigned i = 0; i < frames; ++i) {
      double t0 = now_ms();
      NvCV_Status s = F.run(eff, 0);
      if (s == NVCV_SUCCESS) s = F.streamSync(stream);
      double dt = now_ms() - t0;
      if (s != NVCV_SUCCESS) { step("NvVFX_Run", s, dt); goto done; }
      total += dt; best = dt < best ? dt : best;
    }
    printf("{\"step\": \"NvVFX_Run\", \"ok\": true, \"frames\": %u, \"ms_mean\": %.3f, \"ms_best\": %.3f}\n",
           frames, frames ? total / frames : 0.0, best);
  }
  STEP("download output", F.transfer(&dstGpu, &dstCpu, f32_planar ? 255.0f : 1.0f, stream, &tmp));
  F.streamSync(stream);
  stats(&srcCpu, "input", save);
  stats(&dstCpu, "output", save);

  if (composite && !strcmp(effect, "GreenScreen")) {
    static const unsigned char removal_color[3] = {64, 177, 0};  /* BGR */
    STEP("alloc CPU background", F.alloc(&bgCpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    synth_background((unsigned char *)bgCpu.pixels, w, h, bgCpu.pitch);
    STEP("alloc CPU soft matte", F.alloc(&softCpu, w, h, NVCV_A, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    synth_matte((unsigned char *)softCpu.pixels, w, h, softCpu.pitch);
    STEP("alloc CPU composite", F.alloc(&compCpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    STEP("alloc CPU reference", F.alloc(&refCpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    /* NVIDIA's CPU code: no GPU involved, so this checks the formula check_composite uses */
    STEP("NvCVImage_Composite (CPU, soft matte)", F.composite(&srcCpu, &bgCpu, &softCpu, &refCpu, NULL));
    check_composite("composite cpu", &srcCpu, &bgCpu, NULL, &softCpu, &refCpu);
    STEP("alloc GPU background", F.alloc(&bgGpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("alloc GPU soft matte", F.alloc(&softGpu, w, h, NVCV_A, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("alloc GPU composite", F.alloc(&compGpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("upload background", F.transfer(&bgCpu, &bgGpu, 1.0f, stream, &tmp));
    STEP("upload soft matte", F.transfer(&softCpu, &softGpu, 1.0f, stream, &tmp));
    STEP("NvCVImage_Composite (GPU, soft matte)", F.composite(&srcGpu, &bgGpu, &softGpu, &compGpu, stream));
    STEP("download composite", F.transfer(&compGpu, &compCpu, 1.0f, stream, &tmp));
    F.streamSync(stream);
    check_composite("composite gpu", &srcCpu, &bgCpu, NULL, &softCpu, &compCpu);
    check_same("composite gpu vs cpu", &compCpu, &refCpu);
    /* background replacement as the application does it: NVIDIA's matte from the segmentation */
    STEP("NvCVImage_Composite (GPU, segmentation matte)", F.composite(&srcGpu, &bgGpu, &dstGpu, &compGpu, stream));
    STEP("download composite", F.transfer(&compGpu, &compCpu, 1.0f, stream, &tmp));
    F.streamSync(stream);
    check_composite("composite", &srcCpu, &bgCpu, NULL, &dstCpu, &compCpu);
    stats(&compCpu, "composite", save);
    /* background removal: a constant colour, which acts as a 1x1 background in the buffers' memory */
    STEP("NvCVImage_CompositeOverConstant (CPU, soft matte)",
         F.compositeConst(&srcCpu, &softCpu, removal_color, &refCpu, NULL));
    check_composite("removal cpu", &srcCpu, NULL, removal_color, &softCpu, &refCpu);
    STEP("alloc CPU colour", F.alloc(&colorCpu, 1, 1, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
    memcpy(colorCpu.pixels, removal_color, 3);
    STEP("alloc GPU colour", F.alloc(&colorGpu, 1, 1, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
    STEP("upload colour", F.transfer(&colorCpu, &colorGpu, 1.0f, stream, &tmp));
    STEP("NvCVImage_CompositeOverConstant (GPU, segmentation matte)",
         F.compositeConst(&srcGpu, &dstGpu, colorGpu.pixels, &compGpu, stream));
    STEP("download removal", F.transfer(&compGpu, &compCpu, 1.0f, stream, &tmp));
    F.streamSync(stream);
    check_composite("removal", &srcCpu, NULL, removal_color, &dstCpu, &compCpu);
    stats(&compCpu, "removal", save);
  }

done:
  printf("{\"step\": \"result\", \"ok\": %s, \"effect\": \"%s\"}\n", g_failed ? "false" : "true", effect);
  if (eff && state[0]) F.deallocState(eff, state[0]);
  if (eff) F.destroy(eff);
  F.dealloc(&srcCpu); F.dealloc(&srcGpu); F.dealloc(&maskGpu); F.dealloc(&dstGpu);
  F.dealloc(&dstCpu); F.dealloc(&tmp); F.dealloc(&bgCpu); F.dealloc(&bgGpu);
  F.dealloc(&compGpu); F.dealloc(&compCpu); F.dealloc(&colorCpu); F.dealloc(&colorGpu);
  F.dealloc(&softCpu); F.dealloc(&softGpu); F.dealloc(&refCpu);
  return g_failed;
}
