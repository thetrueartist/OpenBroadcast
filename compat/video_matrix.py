"""Part C of the AMD hardware test: NVIDIA's Video Effects and AR runtimes through ZLUDA (Windows).

    python compat\\video_matrix.py --dir C:\\maxine\\video --zluda C:\\maxine\\zluda-build\\zluda
    python compat\\video_matrix.py --dir C:\\maxine\\video-ref --native      # NVIDIA GPU: reference run
    python compat\\video_matrix.py --dir C:\\maxine\\video --zluda ... --reference C:\\maxine\\video-ref

What it does:

  1. fetches NVIDIA's Video Effects 0.7.6 and AR 0.8.7 runtime installers (Ampere builds, the sm_86
     code the translator handles) from NVIDIA's public Broadcast download page, or takes them from
     --nvidia-files, and unpacks them with 7-Zip without running them;
  2. gets this project's two harnesses (compat/maxine_harness): from --harness-dir, else built here
     if a C compiler is on PATH, else the `maxine-harness-win64.zip` asset of this repository's
     GitHub releases;
  3. runs every effect configuration of both runtimes through ZLUDA, with load-time translation of
     SASS-only kernels (patch 0002), saving each output image and every AR output;
  4. with --reference (the output of the same command run with --native on an NVIDIA GPU),
     compares each output with NVIDIA's: PSNR and largest difference for images, IoU for masks and
     boxes, mean pixel error for landmarks, absolute differences for gaze and expressions.

A face is needed for the AR features and for segmentation to mean anything: pass --input with a
photo of yourself (PPM, or PNG/JPEG if OpenCV or Pillow is installed). Without it a synthetic
frame is used, face detection is expected to find nothing, and the report says so.

Results go to <dir>/video_results.json and <dir>/video_report.md. Outputs are written under
<dir>/outputs. Only names, sizes and hashes of NVIDIA's files are recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SDK = "https://international.download.nvidia.com/Windows/broadcast/sdk/"
INSTALLERS = {"vfx": SDK + "VFX/nvidia_video_effects_sdk_installer_v0.7.6_ampere.exe",
              "ar": SDK + "AR/nvidia_ar_sdk_installer_v0.8.7_ampere.exe"}
#: NVIDIA's MIT-licensed SDK headers, at the commits the harnesses were written against
HEADERS = {"vfx": ("Maxine-VFX-SDK", "f12bd18929e9065cff4f24cb93ac5f4202dc1c4a", "nvvfx/include",
                   ("nvVideoEffects.h", "nvCVImage.h", "nvCVStatus.h")),
           "ar": ("Maxine-AR-SDK", "f54db7ecaa0534b696d6194ac7252fc39e4d94a1", "nvar/include",
                  ("nvAR.h", "nvAR_defs.h", "nvCVImage.h", "nvCVStatus.h"))}
HARNESS_ASSET = "maxine-harness-win64.zip"
UA = {"User-Agent": "maxine-compat-test"}

#: (runtime, name, effect or feature, harness arguments). The same list the mock-driver runs use.
CONFIGS = [
    ("vfx", "greenscreen_m0", "GreenScreen", ["--mode", "0", "--frames", "5"]),
    ("vfx", "greenscreen_m1", "GreenScreen", ["--mode", "1", "--frames", "5"]),
    ("vfx", "greenscreen_m2", "GreenScreen", ["--mode", "2", "--frames", "5"]),
    ("vfx", "greenscreen_m3", "GreenScreen", ["--mode", "3", "--frames", "5"]),
    # background replacement and removal: NVCVImage's own GPU compositing over NVIDIA's matte,
    # checked against the same composite computed on the CPU
    ("vfx", "greenscreen_composite", "GreenScreen", ["--mode", "0", "--frames", "5", "--composite", "1"]),
    ("vfx", "bgblur", "BackgroundBlur", ["--strength", "0.5", "--frames", "5"]),
    ("vfx", "denoise_s0", "Denoising", ["--strength", "0", "--frames", "5"]),
    ("vfx", "denoise_s1", "Denoising", ["--strength", "1", "--frames", "5"]),
    ("vfx", "superres_m0", "SuperRes", ["--mode", "0", "--scale", "2", "--frames", "3"]),
    ("vfx", "superres_m1", "SuperRes", ["--mode", "1", "--scale", "2", "--frames", "3"]),
    ("vfx", "artifact_m0", "ArtifactReduction", ["--mode", "0", "--frames", "3"]),
    ("vfx", "artifact_m1", "ArtifactReduction", ["--mode", "1", "--frames", "3"]),
    ("vfx", "upscale", "Upscale", ["--strength", "0.4", "--scale", "2", "--frames", "3"]),
    ("ar", "facebox", "FaceBoxDetection", ["--frames", "5"]),
    ("ar", "landmarks", "LandmarkDetection", ["--frames", "5"]),
    ("ar", "gaze", "GazeRedirection", ["--frames", "5"]),
    ("ar", "bodybox", "BodyDetection", ["--frames", "5"]),
    ("ar", "bodypose", "BodyPoseEstimation", ["--frames", "5"]),
    ("ar", "expressions", "FaceExpressions", ["--frames", "5"]),
]
#: Broadcast feature each configuration underlies (docs/nvidia-runtime-parity.md)
FEATURE = {"greenscreen": "background removal / replacement", "bgblur": "background blur",
           "denoise": "video noise removal", "superres": "video super resolution",
           "artifact": "video artifact reduction", "upscale": "video upscaling",
           "facebox": "auto frame", "landmarks": "auto frame, eye contact", "gaze": "eye contact",
           "bodybox": "auto frame (body)", "bodypose": "body tracking", "expressions": "face expressions"}


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"  downloading {url}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seven_zip() -> str:
    for c in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if c and Path(c).exists():
            return c
    sys.exit("7-Zip not found: install it from https://www.7-zip.org/ (it unpacks NVIDIA's installers "
             "without running them)")


def runtimes(root: Path, nvidia_files: str) -> tuple[dict[str, Path], dict]:
    """Unpacked runtime folders, and the names, sizes and hashes of the installers. Each installer
    is NVIDIA's own, checked against its pin in compat/pins.py, downloaded or supplied."""
    sys.path.insert(0, str(HERE))
    import pins
    out, record = {}, {}
    for kind, url in INSTALLERS.items():
        name = url.rsplit("/", 1)[1]
        try:
            src = pins.installer(name, root / "downloads", nvidia_files)
        except pins.PinError as e:
            sys.exit(f"{e}. NVIDIA's installer must be exactly the pinned one (compat/pins.py).")
        def unpack(d, src=src, name=name):
            print(f"  unpacking {name}", flush=True)
            subprocess.run([seven_zip(), "x", "-y", f"-o{d}", str(src)], check=True, stdout=subprocess.DEVNULL)
        dest = pins.extracted(root / kind, "NVVideoEffects.dll" if kind == "vfx" else "nvARPose.dll", src, name, unpack)
        out[kind] = dest
        record[kind] = {"installer": name, "bytes": src.stat().st_size, "sha256": pins.INSTALLERS[name][2]}
    return out, record


# -- harnesses ----------------------------------------------------------------------------------

def _compiler() -> list[str] | None:
    for cc in ("x86_64-w64-mingw32-gcc", "gcc", "clang"):
        if shutil.which(cc):
            return [cc, "-O2", "-static"] if "clang" not in cc else [cc, "-O2"]
    return None


def _repo_slug() -> str:
    try:
        url = subprocess.run(["git", "-C", str(ROOT), "config", "--get", "remote.origin.url"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        url = ""
    tail = url.rstrip("/").removesuffix(".git").split("github.com")[-1].lstrip(":/")
    return tail if tail.count("/") == 1 else "thetrueartist/OpenBroadcast"


def harnesses(root: Path, harness_dir: str) -> dict[str, Path]:
    if harness_dir:
        found = {k: Path(harness_dir) / f"{k}_harness.exe" for k in ("vfx", "ar")}
        missing = [str(p) for p in found.values() if not p.exists()]
        if missing:
            sys.exit(f"not found: {', '.join(missing)}")
        return found
    build = root / "harness"
    found = {k: build / f"{k}_harness.exe" for k in ("vfx", "ar")}
    if all(p.exists() for p in found.values()):
        return found
    cc = _compiler()
    if cc:
        print(f"  building the harnesses with {cc[0]}", flush=True)
        for kind, (repo, commit, path, files) in HEADERS.items():
            inc = build / "include" / kind
            for f in files:
                fetch(f"https://raw.githubusercontent.com/NVIDIA-Maxine/{repo}/{commit}/{path}/{f}", inc / f)
            subprocess.run(cc + ["-I", str(inc), "-o", str(found[kind]),
                                 str(HERE / "maxine_harness" / f"{kind}_harness.c")], check=True)
        return found
    slug = _repo_slug()
    print(f"  no C compiler on PATH: fetching {HARNESS_ASSET} from {slug}'s releases", flush=True)
    api = f"https://api.github.com/repos/{slug}/releases?per_page=30"
    with urllib.request.urlopen(urllib.request.Request(api, headers=UA), timeout=60) as r:
        releases = json.load(r)
    rel = next((rel for rel in releases if any(a["name"] == HARNESS_ASSET for a in rel.get("assets", []))), None)
    assets = {a["name"]: a for a in (rel or {}).get("assets", [])}
    asset = assets.get(HARNESS_ASSET)
    if asset is None:
        sys.exit(f"no release of {slug} has {HARNESS_ASSET}. Install MinGW-w64 (gcc) and re-run, or pass "
                 "--harness-dir with vfx_harness.exe and ar_harness.exe built by "
                 "compat/maxine_harness/build.sh")
    z = fetch(asset["browser_download_url"], build / HARNESS_ASSET)
    side = assets.get(HARNESS_ASSET + ".sha256")
    if side is None:
        sys.exit(f"the release with {HARNESS_ASSET} publishes no .sha256 for it; not using it")
    with urllib.request.urlopen(urllib.request.Request(side["browser_download_url"], headers=UA),
                                timeout=60) as r:
        want = r.read().decode().split()[0].lower()
    if sha256(z) != want:
        z.unlink()
        sys.exit(f"{HARNESS_ASSET}: SHA-256 does not match the published {want}; deleted, re-run to retry")
    with zipfile.ZipFile(z) as zf:
        if "SHA256SUMS" not in zf.namelist():
            sys.exit(f"{HARNESS_ASSET} has no SHA256SUMS; not using it")
        zf.extractall(build)
        sums = zf.read("SHA256SUMS").decode()
    for line in sums.splitlines():   # the archive's own list: the extracted files are the built ones
        h, name = line.split()[:2]
        if sha256(build / name.lstrip("*")) != h.lower():
            sys.exit(f"{name} does not match the SHA256SUMS in {HARNESS_ASSET}")
    return found


# -- input ----------------------------------------------------------------------------------------

def input_ppm(src: str, dest: Path) -> Path | None:
    """The --input image as a binary PPM the harnesses can read."""
    if not src:
        return None
    p = Path(src)
    if p.suffix.lower() == ".ppm":
        return p
    try:
        import cv2
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("unreadable")
        rgb = img[:, :, ::-1]
    except ImportError:
        from PIL import Image
        rgb = __import__("numpy").asarray(Image.open(p).convert("RGB"))
    h, w = rgb.shape[:2]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode() + rgb.astype("uint8").tobytes())
    return dest


# -- running ----------------------------------------------------------------------------------------

def translator_env(out: Path, cache: str) -> dict:
    sys.path.insert(0, str(HERE / "sasslift"))
    from toolchain import fetch_nvdisasm
    nvd = fetch_nvdisasm(Path(cache) if cache else None, quiet=False)
    return {"ZLUDA_SASS_TRANSLATOR": str(HERE / "sasslift" / "translate_module.py"),
            "ZLUDA_SASS_PYTHON": sys.executable, "SASSLIFT_NVDISASM": str(nvd),
            "ZLUDA_SASS_TRANSLATOR_LOG": str(out / "sass_translator.jsonl")}


def run_one(cmd: list[str], env: dict, log_dir: Path, name: str, timeout: float) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    full_env = dict(os.environ, **env)
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=full_env, timeout=timeout, errors="replace")
        rc, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = "timeout"
        so = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
    (log_dir / f"{name}.stdout.txt").write_text(so, encoding="utf-8")
    (log_dir / f"{name}.stderr.txt").write_text(se, encoding="utf-8")
    steps = []
    for line in so.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                steps.append(json.loads(line))
            except ValueError:
                pass
    result = next((s for s in steps if s.get("step") == "result"), {})
    run_step = next((s for s in steps if s.get("step") in ("NvVFX_Run", "NvAR_Run")), {})
    failed = next((s for s in steps if s.get("ok") is False), None)
    ok = bool(result.get("ok"))
    # checks of a GPU result against the same computation on the CPU (compositing)
    checks = [s for s in steps if str(s.get("step", "")).startswith("check ")]
    bad = next((c for c in checks if c.get("match") is False), None)
    if ok and bad:
        ok, failed = False, {"step": bad["step"], "error": f"differs from the CPU result by up to "
                             f"{bad.get('max_abs_diff')} ({bad.get('over_tolerance')} components over "
                             f"{bad.get('tolerance')})"}
    elif ok and "--composite" in cmd and not checks:
        ok, failed = False, {"step": "check composite",
                             "error": "the harness did not composite: rebuild it from this checkout"}
    return {"name": name, "exit_code": rc, "ok": ok, "seconds": round(time.perf_counter() - t0, 2),
            "ms_per_frame": run_step.get("ms_mean"), "ms_best": run_step.get("ms_best"),
            "first_failure": failed, "outputs": next((s for s in steps if s.get("step") == "outputs"), None),
            "stats": [s for s in steps if str(s.get("step", "")).startswith("stats")], "checks": checks}


# -- comparison ----------------------------------------------------------------------------------

def read_pnm(path: Path):
    import numpy as np
    data = path.read_bytes()
    parts, pos = [], 0
    while len(parts) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(data[pos:end])
        pos = end
    pos += 1
    magic, w, h = parts[0], int(parts[1]), int(parts[2])
    chans = 3 if magic == b"P6" else 1
    return np.frombuffer(data[pos:pos + w * h * chans], np.uint8).reshape(h, w, chans)


def compare_images(a: Path, b: Path, mask: bool) -> dict:
    import numpy as np
    x, y = read_pnm(a).astype(np.float64), read_pnm(b).astype(np.float64)
    if x.shape != y.shape:
        return {"error": f"shapes differ: {x.shape} vs {y.shape}"}
    mse = float(((x - y) ** 2).mean())
    out = {"psnr_db": round(10 * math.log10(255 ** 2 / mse), 2) if mse else "identical",
           "max_abs_diff": int(np.abs(x - y).max()), "mean_abs_diff": round(float(np.abs(x - y).mean()), 4)}
    if mask:
        fa, fb = x[..., 0] >= 128, y[..., 0] >= 128
        union = int((fa | fb).sum())
        out["mask_iou"] = round(int((fa & fb).sum()) / union, 4) if union else 1.0
    return out


def _iou(p: list, q: list) -> float:
    ax2, ay2, bx2, by2 = p[0] + p[2], p[1] + p[3], q[0] + q[2], q[1] + q[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(p[0], q[0])), max(0.0, min(ay2, by2) - max(p[1], q[1]))
    inter, union = iw * ih, p[2] * p[3] + q[2] * q[3] - iw * ih
    return inter / union if union > 0 else 0.0


def compare_ar(a: Path, b: Path) -> dict:
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    out = {"boxes": [len(x["boxes"]), len(y["boxes"])]}
    if x["boxes"] and y["boxes"]:
        out["box_iou"] = round(_iou(x["boxes"][0], y["boxes"][0]), 4)
    for key in ("points", "keypoints3d"):
        if x[key] and y[key] and len(x[key]) == len(y[key]):
            d = [math.dist(p, q) for p, q in zip(x[key], y[key])]
            out[f"{key}_mean_error"] = round(sum(d) / len(d), 4)
            out[f"{key}_max_error"] = round(max(d), 4)
    if x["expressions"] and len(x["expressions"]) == len(y["expressions"]):
        out["expressions_max_abs_diff"] = round(max(abs(p - q) for p, q in zip(x["expressions"], y["expressions"])), 5)
    if any(x["gaze"]) or any(y["gaze"]):
        out["gaze_abs_diff"] = [round(abs(p - q), 5) for p, q in zip(x["gaze"], y["gaze"])]
    return out


def compare(out_dir: Path, ref_dir: Path) -> dict:
    res = {}
    for _kind, name, effect, _args in CONFIGS:
        mine, ref = out_dir / "outputs", ref_dir / "outputs"
        entry = {}
        for suffix in ("output.ppm", "output.pgm"):
            if (mine / f"{name}_{suffix}").exists() and (ref / f"{name}_{suffix}").exists():
                entry["image"] = compare_images(ref / f"{name}_{suffix}", mine / f"{name}_{suffix}",
                                                mask=effect == "GreenScreen")
        for extra in ("composite", "removal"):
            if (mine / f"{name}_{extra}.ppm").exists() and (ref / f"{name}_{extra}.ppm").exists():
                entry[extra] = compare_images(ref / f"{name}_{extra}.ppm", mine / f"{name}_{extra}.ppm", mask=False)
        if (mine / f"{name}_outputs.json").exists() and (ref / f"{name}_outputs.json").exists():
            entry["ar"] = compare_ar(ref / f"{name}_outputs.json", mine / f"{name}_outputs.json")
        res[name] = entry or {"error": "no output to compare (one of the runs did not produce it)"}
    return res


# -- report ----------------------------------------------------------------------------------------

#: configurations OpenBroadcast's own VFX binding repeats, with the harness's arguments
APP_CHECKS = [("greenscreen_m0", "GreenScreen", ["--mode", "0", "--frames", "5"]),
              ("bgblur", "BackgroundBlur", ["--strength", "0.5", "--frames", "5"]),
              ("denoise_s1", "Denoising", ["--strength", "1", "--frames", "5"]),
              ("greenscreen_composite", "Composite", ["--mode", "0", "--frames", "5"]),
              ("greenscreen_composite", "Remove", ["--mode", "0", "--frames", "5"])]
#: the harness output each app check is compared with
APP_REFERENCE = {"Composite": "composite", "Remove": "removal"}
#: background effects the camera stack is run with (denoise, eye contact, background, auto frame)
STACK_BACKGROUNDS = ("blur", "replace")
#: AR features OpenBroadcast's binding repeats: (configuration, feature, output kind)
AR_APP_CHECKS = [("facebox", "FaceBoxDetection", "json"), ("gaze", "GazeRedirection", "ppm")]


def merge(previous: dict, new: dict, only: set) -> dict:
    """A partial re-run (--only) replaces the entries it re-ran and keeps the rest of the earlier
    full run, so one failed configuration can be retried without repeating the others."""
    out = dict(previous)
    order = [name for _k, name, _e, _a in CONFIGS]
    runs = {r["name"]: r for r in previous.get("runs", [])}
    runs.update({r["name"]: r for r in new.get("runs", [])})
    out["runs"] = sorted(runs.values(),
                         key=lambda r: order.index(r["name"]) if r["name"] in order else len(order))
    for key, group in (("app_engine", "app"), ("stacks", "stacks")):
        if group in only:
            out[key] = new.get(key, [])
    for key in ("translator", "comparison", "input", "input_sha256", "installers"):
        if new.get(key) is not None:
            out[key] = new[key]
    out["rerun"] = sorted(set(previous.get("rerun", [])) | only)
    return out


def report(record: dict) -> str:
    lines = ["# Video Effects and AR: NVIDIA's runtimes " + ("natively" if record["native"] else "through ZLUDA"), ""]
    if record.get("input") is None:
        lines += ["No --input photo was given: the synthetic frame has no face, so face, landmark, gaze and",
                  "expression results are not meaningful, and segmentation has no person to find.", ""]
    lines += ["| configuration | Broadcast feature | result | ms/frame | first failure |", "|---|---|---|---|---|"]
    for r in record["runs"]:
        fam = r["name"].split("_")[0]
        fail = r["first_failure"]
        lines.append(f"| {r['name']} | {FEATURE.get(fam, '')} | {'ok' if r['ok'] else 'FAILED'} | "
                     f"{r['ms_per_frame'] if r['ms_per_frame'] is not None else '-'} | "
                     f"{(fail or {}).get('step', '') + ' ' + str((fail or {}).get('error', '')) if fail else ''} |")
    if record.get("app_engine"):
        lines += ["", "## OpenBroadcast's NVIDIA engine", "",
                  "The app's own binding (openbroadcast/nvidia/vfx.py) on the same runtime and photo, "
                  "compared with the harness's output.", "",
                  "| configuration | result | same as the harness |", "|---|---|---|"]
        for r in record["app_engine"]:
            c = r.get("compare") or {}
            same = ("identical" if c.get("identical") else
                    f"max difference {c.get('max_abs_diff')}" if c else "not compared")
            lines.append(f"| {r['name']} | {r.get('status', 'no output')} {r.get('error', '')} | {same} |")
    if record.get("stacks"):
        lines += ["", "## Effects together", "",
                  "Video noise removal, eye contact, the background effect and auto frame's face detection "
                  "on every frame with all models loaded in one process; afterwards each stage is replayed "
                  "alone on its recorded inputs and must give identical output.", "",
                  "| stack | result | ms per frame (median) | 30 fps | stages that differ alone |", "|---|---|---|---|---|"]
        for r in record["stacks"]:
            differ = [k for k, v in (r.get("replay") or {}).items() if not v.get("identical")]
            lines.append(f"| {r['name']} | {r.get('status', 'no output')} {r.get('error', '')} | "
                         f"{(r.get('frame_ms') or {}).get('median', '-')} | "
                         f"{'yes' if r.get('realtime_30fps') else 'no' if 'realtime_30fps' in r else '-'} | "
                         f"{', '.join(differ) or ('none' if r.get('replay') else '-')} |")
    if record.get("translator"):
        t = record["translator"]
        lines += ["", "## Load-time translation", "", "```", json.dumps(t, indent=1)[:4000], "```"]
    if record.get("comparison"):
        lines += ["", "## Compared with NVIDIA's own run", "",
                  "Numerical closeness, not visual similarity: PSNR and differences per output.", "",
                  "| configuration | comparison |", "|---|---|"]
        for name, c in record["comparison"].items():
            lines.append(f"| {name} | {json.dumps(c)[:300]} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="work directory, outside this repository")
    ap.add_argument("--zluda", default="", help="patched ZLUDA folder (zluda.exe, nvcuda.dll)")
    ap.add_argument("--native", action="store_true", help="run on an NVIDIA GPU without ZLUDA (reference)")
    ap.add_argument("--nvidia-files", default="", help="folder holding the two installers")
    ap.add_argument("--harness-dir", default="", help="folder with vfx_harness.exe and ar_harness.exe")
    ap.add_argument("--input", default="", help="a photo with a face (PPM, PNG or JPEG)")
    ap.add_argument("--reference", default="", help="--dir of a --native run to compare against")
    ap.add_argument("--sasslift-cache", default="", help="where the translator keeps the pinned nvdisasm")
    ap.add_argument("--only", default="",
                    help="comma-separated configuration names, and/or `app` (OpenBroadcast's binding "
                         "checks) or `stacks`; merged into the earlier results")
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    if not a.native and not a.zluda:
        ap.error("give --zluda (AMD run) or --native (NVIDIA reference run)")
    root = Path(a.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print("runtimes", flush=True)
    rts, installers = runtimes(root, a.nvidia_files)
    print("harnesses", flush=True)
    exes = harnesses(root, a.harness_dir)
    picture = input_ppm(a.input, root / "input.ppm")
    env = {} if a.native else translator_env(root, a.sasslift_cache)
    only = set(filter(None, a.only.split(",")))
    if not a.native and not only:   # a partial re-run appends to the log of the full run
        Path(env["ZLUDA_SASS_TRANSLATOR_LOG"]).unlink(missing_ok=True)
    prefix = [] if a.native else [str(Path(a.zluda) / "zluda.exe"), "--"]
    outputs = root / "outputs"
    outputs.mkdir(exist_ok=True)
    record = {"native": a.native, "installers": installers, "input": str(picture) if picture else None,
              "input_sha256": sha256(picture) if picture else None, "runs": []}
    for kind, name, effect, args in CONFIGS:
        if only and name not in only:
            continue
        cmd = prefix + [str(exes[kind]), str(rts[kind]), effect] + args + ["--save", str(outputs / name)]
        if picture:
            cmd += ["--input", str(picture)]
        print(f"  {name}", flush=True)
        r = run_one(cmd, env, root / "logs", name, a.timeout)
        print(f"    {'ok' if r['ok'] else 'FAILED'} ({r['seconds']} s)", flush=True)
        record["runs"].append(r)
    # OpenBroadcast's own binding (openbroadcast/nvidia/vfx.py) on the same runtime and photo: its
    # outputs should equal the harness's, since both drive the same effect the same way
    record["app_engine"] = []
    if picture and (not only or "app" in only):
        for config, effect, args in APP_CHECKS:
            ext = "pgm" if effect == "GreenScreen" else "ppm"
            ref = APP_REFERENCE.get(effect, "output")
            name = config if ref == "output" else f"{config}_{ref}"
            cmd = prefix + [sys.executable, "-m", "openbroadcast.nvidia.vfx", "--runtime", str(rts["vfx"]),
                            "--effect", effect, "--input", str(picture), "--out", str(outputs / f"{name}_app.{ext}"),
                            "--compare", str(outputs / f"{config}_{ref}.{ext}")] + args
            print(f"  app engine: {name}", flush=True)
            r = run_one(cmd, dict(env, PYTHONPATH=str(HERE.parent)), root / "logs", f"app_{name}", a.timeout)
            log_ = (root / "logs" / f"app_{name}.stdout.txt").read_text(encoding="utf-8", errors="replace")
            rec_ = next((json.loads(ln) for ln in reversed(log_.splitlines()) if ln.startswith("{")), {})
            record["app_engine"].append({"name": name, "exit_code": r["exit_code"], **rec_})
        for name, feature, ext in AR_APP_CHECKS:
            ref = outputs / (f"{name}_outputs.json" if ext == "json" else f"{name}_output.ppm")
            cmd = prefix + [sys.executable, "-m", "openbroadcast.nvidia.ar", "--runtime", str(rts["ar"]),
                            "--feature", feature, "--input", str(picture), "--out", str(outputs / f"{name}_app.{ext}"),
                            "--frames", "5", "--compare", str(ref)]
            print(f"  app engine: {name}", flush=True)
            r = run_one(cmd, dict(env, PYTHONPATH=str(HERE.parent)), root / "logs", f"app_{name}", a.timeout)
            log_ = (root / "logs" / f"app_{name}.stdout.txt").read_text(encoding="utf-8", errors="replace")
            rec_ = next((json.loads(ln) for ln in reversed(log_.splitlines()) if ln.startswith("{")), {})
            record["app_engine"].append({"name": name, "exit_code": r["exit_code"], **rec_})
    # NVIDIA's effects stacked as Broadcast stacks them, all loaded in one process: every stage on
    # every frame, then each stage replayed alone on its recorded inputs (openbroadcast/nvidia/stack.py)
    record["stacks"] = []
    if picture and (not only or "stacks" in only):
        for background in STACK_BACKGROUNDS:
            name = f"stack_camera_{background}"
            cmd = prefix + [sys.executable, "-m", "openbroadcast.nvidia.stack", "camera", "--vfx", str(rts["vfx"]),
                            "--ar", str(rts["ar"]), "--input", str(picture), "--background", background,
                            "--frames", "10", "--out", str(outputs / f"{name}.ppm")]
            print(f"  {name}", flush=True)
            r = run_one(cmd, dict(env, PYTHONPATH=str(HERE.parent)), root / "logs", name, a.timeout)
            log_ = (root / "logs" / f"{name}.stdout.txt").read_text(encoding="utf-8", errors="replace")
            rec_ = next((json.loads(ln) for ln in reversed(log_.splitlines()) if ln.startswith("{")), {})
            record["stacks"].append({"name": name, "exit_code": r["exit_code"], **rec_})
    if not a.native:
        sys.path.insert(0, str(HERE))
        from run_matrix import translator_summary
        record["translator"] = translator_summary(Path(env["ZLUDA_SASS_TRANSLATOR_LOG"]))
    if a.reference:
        record["comparison"] = compare(root, Path(a.reference).resolve())
    if only and (root / "video_results.json").exists():
        record = merge(json.loads((root / "video_results.json").read_text(encoding="utf-8")), record, only)
    (root / "video_results.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    (root / "video_report.md").write_text(report(record), encoding="utf-8")
    ok = sum(r["ok"] for r in record["runs"])
    print(f"\n{ok}/{len(record['runs'])} configurations completed. report: {root / 'video_report.md'}")
    return 0 if ok == len(record["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
