/* Drive one NVIDIA AR SDK (0.8.x) feature through its public C API and report every step.
 * Written for this project against NVIDIA's MIT-licensed headers; loads nvARPose.dll and
 * NVCVImage.dll from a runtime folder the user installed.
 *
 *   ar_harness.exe <runtime dir> <feature> [--frames N] [--input image.ppm] [--save out_prefix]
 *
 * feature: FaceBoxDetection | LandmarkDetection | GazeRedirection | BodyDetection |
 *          BodyPoseEstimation | FaceExpressions
 *
 * Output: one JSON object per line on stdout. Parameter names, the order of configuration, load
 * and input/output binding follow NVIDIA's own sample apps (GazeEngine, FaceEngine, BodyEngine,
 * ExpressionApp). Under the mock CUDA driver kernels do not execute, so detections are empty
 * there; on a GPU they are real.
 */
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvAR.h"
#include "nvAR_defs.h"
#include "nvCVImage.h"

typedef NvCV_Status (*pCreate)(NvAR_FeatureID, NvAR_FeatureHandle *);
typedef NvCV_Status (*pHandle)(NvAR_FeatureHandle);
typedef NvCV_Status (*pSetString)(NvAR_FeatureHandle, const char *, const char *);
typedef NvCV_Status (*pSetU32)(NvAR_FeatureHandle, const char *, unsigned);
typedef NvCV_Status (*pSetS32)(NvAR_FeatureHandle, const char *, int);
typedef NvCV_Status (*pGetU32)(NvAR_FeatureHandle, const char *, unsigned *);
typedef NvCV_Status (*pSetObject)(NvAR_FeatureHandle, const char *, void *, unsigned long);
typedef NvCV_Status (*pSetF32Array)(NvAR_FeatureHandle, const char *, float *, int);
typedef NvCV_Status (*pSetStream)(NvAR_FeatureHandle, const char *, CUstream);
typedef NvCV_Status (*pStreamCreate)(CUstream *);
typedef NvCV_Status (*pGetVersion)(unsigned *);
typedef NvCV_Status (*pAlloc)(NvCVImage *, unsigned, unsigned, NvCVImage_PixelFormat,
                              NvCVImage_ComponentType, unsigned, unsigned, unsigned);
typedef void (*pDealloc)(NvCVImage *);
typedef NvCV_Status (*pTransfer)(const NvCVImage *, NvCVImage *, float, CUstream, NvCVImage *);
typedef const char *(*pErrStr)(NvCV_Status);

static struct {
  pCreate create; pHandle load, run, destroy; pSetString setString; pSetU32 setU32; pSetS32 setS32;
  pGetU32 getU32; pSetObject setObject; pSetF32Array setF32Array; pSetStream setStream;
  pStreamCreate streamCreate; pGetVersion getVersion; pAlloc alloc; pDealloc dealloc;
  pTransfer transfer; pErrStr errStr;
} F;

static int g_failed = 0;

static double now_ms(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
}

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

/* A rough face: skin-toned ellipse with two dark eyes and a mouth, over a gradient. BGR u8. */
static void synth(unsigned char *px, unsigned w, unsigned h, int pitch) {
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x) {
      double fx = ((double)x - w * 0.5) / (h * 0.28), fy = ((double)y - h * 0.5) / (h * 0.38);
      double ex1 = ((double)x - (w * 0.5 - h * 0.11)) / (h * 0.04), ex2 = ((double)x - (w * 0.5 + h * 0.11)) / (h * 0.04);
      double ey = ((double)y - h * 0.43) / (h * 0.025);
      double mx = ((double)x - w * 0.5) / (h * 0.09), my = ((double)y - h * 0.65) / (h * 0.02);
      unsigned char *p = px + y * pitch + 3 * x;
      int face = fx * fx + fy * fy < 1.0;
      int eye = ex1 * ex1 + ey * ey < 1.0 || ex2 * ex2 + ey * ey < 1.0;
      int mouth = mx * mx + my * my < 1.0;
      if (eye) { p[0] = 30; p[1] = 25; p[2] = 25; }
      else if (mouth) { p[0] = 60; p[1] = 50; p[2] = 150; }
      else if (face) { p[0] = 120; p[1] = 150; p[2] = 210; }
      else { p[0] = (unsigned char)(60 + 100 * x / w); p[1] = 90; p[2] = (unsigned char)(70 + 60 * y / h); }
    }
}

static int load_ppm(const char *path, unsigned char **px, unsigned *w, unsigned *h) {
  FILE *f = fopen(path, "rb");
  int maxv = 0;
  if (!f) return 0;
  if (fscanf(f, "P6 %u %u %d", w, h, &maxv) != 3 || maxv != 255) { fclose(f); return 0; }
  fgetc(f);
  *px = (unsigned char *)malloc((size_t)(*w) * (*h) * 3);
  size_t n = fread(*px, 1, (size_t)(*w) * (*h) * 3, f);
  fclose(f);
  for (size_t i = 0; i < (size_t)(*w) * (*h); ++i) {
    unsigned char t = (*px)[3 * i]; (*px)[3 * i] = (*px)[3 * i + 2]; (*px)[3 * i + 2] = t;
  }
  return n == (size_t)(*w) * (*h) * 3;
}

static void save_bgr_ppm(const NvCVImage *im, const char *save, const char *name) {
  if (!save || im->numComponents != 3) return;
  char path[MAX_PATH];
  snprintf(path, sizeof path, "%s_%s.ppm", save, name);
  FILE *f = fopen(path, "wb");
  if (!f) return;
  fprintf(f, "P6\n%u %u\n255\n", im->width, im->height);
  for (unsigned y = 0; y < im->height; ++y) {
    const unsigned char *row = (const unsigned char *)im->pixels + (size_t)y * im->pitch;
    for (unsigned x = 0; x < im->width; ++x) { fputc(row[3 * x + 2], f); fputc(row[3 * x + 1], f); fputc(row[3 * x], f); }
  }
  fclose(f);
}

static void image_stats(const NvCVImage *im, const char *name) {
  double sum = 0;
  long long n = 0;
  for (unsigned y = 0; y < im->height; ++y) {
    const unsigned char *row = (const unsigned char *)im->pixels + (size_t)y * im->pitch;
    for (unsigned x = 0; x < im->width * im->numComponents; ++x) { sum += row[x]; ++n; }
  }
  printf("{\"step\": \"stats %s\", \"ok\": true, \"width\": %u, \"height\": %u, \"mean\": %.4f}\n",
         name, im->width, im->height, n ? sum / n : 0.0);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: ar_harness <runtime dir> <feature> [options]\n");
    return 2;
  }
  const char *rt = argv[1], *feature = argv[2], *input = NULL, *save = NULL;
  unsigned frames = 3, w = 640, h = 480;
  for (int i = 3; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--frames")) frames = (unsigned)atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--input")) input = argv[i + 1];
    else if (!strcmp(argv[i], "--save")) save = argv[i + 1];
  }
  SetDllDirectoryA(rt);
  HMODULE cv = LoadLibraryA("NVCVImage.dll"), ar = LoadLibraryA("nvARPose.dll");
  printf("{\"step\": \"load NVCVImage.dll\", \"ok\": %s}\n", cv ? "true" : "false");
  printf("{\"step\": \"load nvARPose.dll\", \"ok\": %s, \"win32_error\": %lu}\n", ar ? "true" : "false",
         ar ? 0UL : GetLastError());
  if (!cv || !ar) return 1;
  F.create = (pCreate)need(ar, "NvAR_Create");
  F.load = (pHandle)need(ar, "NvAR_Load");
  F.run = (pHandle)need(ar, "NvAR_Run");
  F.destroy = (pHandle)need(ar, "NvAR_Destroy");
  F.setString = (pSetString)need(ar, "NvAR_SetString");
  F.setU32 = (pSetU32)need(ar, "NvAR_SetU32");
  F.setS32 = (pSetS32)need(ar, "NvAR_SetS32");
  F.getU32 = (pGetU32)need(ar, "NvAR_GetU32");
  F.setObject = (pSetObject)need(ar, "NvAR_SetObject");
  F.setF32Array = (pSetF32Array)need(ar, "NvAR_SetF32Array");
  F.setStream = (pSetStream)need(ar, "NvAR_SetCudaStream");
  F.streamCreate = (pStreamCreate)need(ar, "NvAR_CudaStreamCreate");
  F.getVersion = (pGetVersion)need(ar, "NvAR_GetVersion");
  F.alloc = (pAlloc)need(cv, "NvCVImage_Alloc");
  F.dealloc = (pDealloc)need(cv, "NvCVImage_Dealloc");
  F.transfer = (pTransfer)need(cv, "NvCVImage_Transfer");
  F.errStr = (pErrStr)need(cv, "NvCV_GetErrorStringFromCode");

  unsigned version = 0;
  F.getVersion(&version);
  printf("{\"step\": \"version\", \"ok\": true, \"version\": \"%u.%u.%u.%u\"}\n", version >> 24,
         (version >> 16) & 255, (version >> 8) & 255, version & 255);

  unsigned char *picture = NULL;
  if (input && !load_ppm(input, &picture, &w, &h)) {
    printf("{\"step\": \"read input %s\", \"ok\": false}\n", input);
    return 1;
  }
  NvCVImage srcCpu, srcGpu, dstGpu, dstCpu, tmp;
  memset(&srcCpu, 0, sizeof srcCpu); memset(&srcGpu, 0, sizeof srcGpu); memset(&dstGpu, 0, sizeof dstGpu);
  memset(&dstCpu, 0, sizeof dstCpu); memset(&tmp, 0, sizeof tmp);
  NvAR_FeatureHandle hnd = NULL;
  CUstream stream = NULL;
  char modelDir[MAX_PATH];
  snprintf(modelDir, sizeof modelDir, "%s\\models", rt);
  /* generous output buffers; sizes come from the feature after Load where it reports them */
  static NvAR_Rect boxes[25];
  static NvAR_Point2f points[512];
  static NvAR_Point3f points3d[512];
  static NvAR_Quaternion quats[512];
  static float conf[512], coeffs[512], gaze[2], headT[3];
  NvAR_BBoxes bboxes = {boxes, 0, 25};
  NvAR_Quaternion pose;
  unsigned count = 0, count2 = 0;
  int is = 0;

  STEP("NvAR_CudaStreamCreate", F.streamCreate(&stream));
  STEP("NvCVImage_Alloc source (CPU)", F.alloc(&srcCpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
  if (picture) {
    for (unsigned y = 0; y < h; ++y) memcpy((unsigned char *)srcCpu.pixels + (size_t)y * srcCpu.pitch, picture + (size_t)y * w * 3, (size_t)w * 3);
  } else {
    synth((unsigned char *)srcCpu.pixels, w, h, srcCpu.pitch);
  }
  STEP("alloc GPU source", F.alloc(&srcGpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
  STEP("upload source", F.transfer(&srcCpu, &srcGpu, 1.0f, stream, &tmp));
  STEP("NvAR_Create", F.create(feature, &hnd));

  /* The SDK header lists TRTModelDir for the detectors and ModelDir for the rest, but runtime
     0.8.7 takes ModelDir for the detectors too. Try the documented one first and record which
     the runtime accepted. */
  if ((!strcmp(feature, "FaceBoxDetection") || !strcmp(feature, "BodyDetection")) &&
      F.setString(hnd, NvAR_Parameter_Config(TRTModelDir), modelDir) == NVCV_SUCCESS) {
    printf("{\"step\": \"NvAR_SetString(TRTModelDir)\", \"ok\": true}\n");
  } else {
    STEP("NvAR_SetString(ModelDir)", F.setString(hnd, NvAR_Parameter_Config(ModelDir), modelDir));
  }
  STEP("NvAR_SetCudaStream", F.setStream(hnd, NvAR_Parameter_Config(CUDAStream), stream));
  STEP("NvAR_SetU32(Temporal)", F.setU32(hnd, NvAR_Parameter_Config(Temporal), 0));
  if (!strcmp(feature, "LandmarkDetection") || !strcmp(feature, "BodyPoseEstimation"))
  {
    /* BatchSize is optional (default 1); runtime 0.8.7 rejects the selector for landmarks */
    NvCV_Status bs = F.setU32(hnd, NvAR_Parameter_Config(BatchSize), 1);
    printf("{\"step\": \"NvAR_SetU32(BatchSize) optional\", \"ok\": true, \"status\": %d}\n", (int)bs);
  }
  if (!strcmp(feature, "BodyPoseEstimation"))
    STEP("NvAR_SetU32(Mode)", F.setU32(hnd, NvAR_Parameter_Config(Mode), 1));
  if (!strcmp(feature, "GazeRedirection")) {
    STEP("NvAR_SetU32(Landmarks_Size)", F.setU32(hnd, NvAR_Parameter_Config(Landmarks_Size), 126));
    STEP("NvAR_SetU32(GazeRedirect)", F.setU32(hnd, NvAR_Parameter_Config(GazeRedirect), 1));
  }
  STEP("NvAR_Load", F.load(hnd));

  STEP("NvAR_SetObject(Input Image)", F.setObject(hnd, NvAR_Parameter_Input(Image), &srcGpu, sizeof(NvCVImage)));
  if (!strcmp(feature, "FaceBoxDetection") || !strcmp(feature, "BodyDetection")) {
    STEP("NvAR_SetObject(Output BoundingBoxes)", F.setObject(hnd, NvAR_Parameter_Output(BoundingBoxes), &bboxes, sizeof(NvAR_BBoxes)));
  } else if (!strcmp(feature, "LandmarkDetection") || !strcmp(feature, "GazeRedirection") || !strcmp(feature, "FaceExpressions")) {
    STEP("NvAR_GetU32(Landmarks_Size)", F.getU32(hnd, NvAR_Parameter_Config(Landmarks_Size), &count));
    if (count > 512) count = 512;
    STEP("NvAR_SetObject(Output Landmarks)", F.setObject(hnd, NvAR_Parameter_Output(Landmarks), points, sizeof(NvAR_Point2f)));
    STEP("NvAR_SetF32Array(Output LandmarksConfidence)", F.setF32Array(hnd, NvAR_Parameter_Output(LandmarksConfidence), conf, (int)count));
    STEP("NvAR_SetObject(Output BoundingBoxes)", F.setObject(hnd, NvAR_Parameter_Output(BoundingBoxes), &bboxes, sizeof(NvAR_BBoxes)));
    if (!strcmp(feature, "GazeRedirection")) {
      STEP("NvAR_SetS32(Input Width)", F.setS32(hnd, NvAR_Parameter_Input(Width), (int)w));
      STEP("NvAR_SetS32(Input Height)", F.setS32(hnd, NvAR_Parameter_Input(Height), (int)h));
      STEP("alloc GPU output", F.alloc(&dstGpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1));
      STEP("alloc CPU output", F.alloc(&dstCpu, w, h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_CPU, 1));
      STEP("NvAR_SetObject(Output Image)", F.setObject(hnd, NvAR_Parameter_Output(Image), &dstGpu, sizeof(NvCVImage)));
      STEP("NvAR_SetF32Array(OutputGazeVector)", F.setF32Array(hnd, NvAR_Parameter_Output(OutputGazeVector), gaze, 2));
      STEP("NvAR_SetF32Array(OutputHeadTranslation)", F.setF32Array(hnd, NvAR_Parameter_Output(OutputHeadTranslation), headT, 3));
      STEP("NvAR_SetObject(HeadPose)", F.setObject(hnd, NvAR_Parameter_Output(HeadPose), &pose, sizeof(NvAR_Quaternion)));
    } else if (!strcmp(feature, "FaceExpressions")) {
      STEP("NvAR_GetU32(ExpressionCount)", F.getU32(hnd, NvAR_Parameter_Config(ExpressionCount), &count2));
      if (count2 > 512) count2 = 512;
      STEP("NvAR_SetF32Array(ExpressionCoefficients)", F.setF32Array(hnd, NvAR_Parameter_Output(ExpressionCoefficients), coeffs, (int)count2));
      STEP("NvAR_SetObject(Output Pose)", F.setObject(hnd, NvAR_Parameter_Output(Pose), &pose, sizeof(NvAR_Quaternion)));
    } else {
      STEP("NvAR_SetObject(Output Pose)", F.setObject(hnd, NvAR_Parameter_Output(Pose), &pose, sizeof(NvAR_Quaternion)));
    }
  } else if (!strcmp(feature, "BodyPoseEstimation")) {
    STEP("NvAR_GetU32(NumKeyPoints)", F.getU32(hnd, NvAR_Parameter_Config(NumKeyPoints), &count));
    if (count > 512) count = 512;
    STEP("NvAR_SetObject(KeyPoints)", F.setObject(hnd, NvAR_Parameter_Output(KeyPoints), points, sizeof(NvAR_Point2f)));
    STEP("NvAR_SetObject(KeyPoints3D)", F.setObject(hnd, NvAR_Parameter_Output(KeyPoints3D), points3d, sizeof(NvAR_Point3f)));
    STEP("NvAR_SetObject(JointAngles)", F.setObject(hnd, NvAR_Parameter_Output(JointAngles), quats, sizeof(NvAR_Quaternion)));
    STEP("NvAR_SetF32Array(KeyPointsConfidence)", F.setF32Array(hnd, NvAR_Parameter_Output(KeyPointsConfidence), conf, (int)count));
    STEP("NvAR_SetObject(Output BoundingBoxes)", F.setObject(hnd, NvAR_Parameter_Output(BoundingBoxes), &bboxes, sizeof(NvAR_BBoxes)));
  } else {
    printf("{\"step\": \"unknown feature %s\", \"ok\": false}\n", feature);
    g_failed = 1;
    goto done;
  }
  {
    double best = 1e300, total = 0;
    for (unsigned i = 0; i < frames; ++i) {
      double t0 = now_ms();
      NvCV_Status s = F.run(hnd);
      double dt = now_ms() - t0;
      if (s != NVCV_SUCCESS) { step("NvAR_Run", s, dt); goto done; }
      total += dt; best = dt < best ? dt : best;
    }
    printf("{\"step\": \"NvAR_Run\", \"ok\": true, \"frames\": %u, \"ms_mean\": %.3f, \"ms_best\": %.3f}\n",
           frames, frames ? total / frames : 0.0, best);
  }
  printf("{\"step\": \"outputs\", \"ok\": true, \"boxes\": %u", (unsigned)bboxes.num_boxes);
  if (bboxes.num_boxes)
    printf(", \"box0\": [%.1f, %.1f, %.1f, %.1f]", boxes[0].x, boxes[0].y, boxes[0].width, boxes[0].height);
  if (count) {
    printf(", \"points\": %u, \"point0\": [%.2f, %.2f], \"confidence0\": %.4f", count, points[0].x, points[0].y, conf[0]);
  }
  if (count2) printf(", \"expressions\": %u, \"coefficient0\": %.4f", count2, coeffs[0]);
  if (!strcmp(feature, "GazeRedirection")) printf(", \"gaze\": [%.4f, %.4f]", gaze[0], gaze[1]);
  printf("}\n");
  if (save) {
    /* every output, for comparison with a run on NVIDIA hardware (compat/video_matrix.py) */
    char path[MAX_PATH];
    snprintf(path, sizeof path, "%s_outputs.json", save);
    FILE *f = fopen(path, "w");
    if (f) {
      fprintf(f, "{\"feature\": \"%s\", \"boxes\": [", feature);
      for (unsigned k = 0; k < bboxes.num_boxes; ++k)
        fprintf(f, "%s[%.3f, %.3f, %.3f, %.3f]", k ? ", " : "", boxes[k].x, boxes[k].y, boxes[k].width, boxes[k].height);
      fprintf(f, "], \"points\": [");
      for (unsigned k = 0; k < count; ++k)
        fprintf(f, "%s[%.3f, %.3f]", k ? ", " : "", points[k].x, points[k].y);
      fprintf(f, "], \"confidence\": [");
      for (unsigned k = 0; k < count; ++k) fprintf(f, "%s%.5f", k ? ", " : "", conf[k]);
      fprintf(f, "], \"keypoints3d\": [");
      for (unsigned k = 0; k < count && !strcmp(feature, "BodyPoseEstimation"); ++k)
        fprintf(f, "%s[%.4f, %.4f, %.4f]", k ? ", " : "", points3d[k].x, points3d[k].y, points3d[k].z);
      fprintf(f, "], \"expressions\": [");
      for (unsigned k = 0; k < count2; ++k) fprintf(f, "%s%.5f", k ? ", " : "", coeffs[k]);
      fprintf(f, "], \"gaze\": [%.5f, %.5f], \"head_translation\": [%.5f, %.5f, %.5f]}\n",
              gaze[0], gaze[1], headT[0], headT[1], headT[2]);
      fclose(f);
    }
  }
  if (dstGpu.pixels) {
    STEP("download output", F.transfer(&dstGpu, &dstCpu, 1.0f, stream, &tmp));
    image_stats(&srcCpu, "input");
    image_stats(&dstCpu, "output");
    save_bgr_ppm(&dstCpu, save, "output");
  }
  is = 1;

done:
  printf("{\"step\": \"result\", \"ok\": %s, \"feature\": \"%s\"}\n", (g_failed || !is) ? "false" : "true", feature);
  if (hnd) F.destroy(hnd);
  F.dealloc(&srcCpu); F.dealloc(&srcGpu); F.dealloc(&dstGpu); F.dealloc(&dstCpu); F.dealloc(&tmp);
  return g_failed;
}
