"""Offline checks of the hardware-test workflow: ZLUDA selection, GPU counter parsing, resuming,
partial video re-runs and the results archive. No GPU, no network, no NVIDIA files."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compat"))

import amd_validation  # noqa: E402
import build_zluda_windows  # noqa: E402
import gpu_monitor  # noqa: E402
import video_matrix  # noqa: E402
import zluda_fetch  # noqa: E402


def _fake_zluda(folder: Path, stamp: str | None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for n in ("zluda.exe", "nvcuda.dll"):
        (folder / n).write_bytes(b"MZ")
    if stamp is not None:
        (folder / "_build.txt").write_text(stamp, encoding="utf-8")
    return folder


def test_build_stamp_names_the_commit_and_every_patch():
    stamp = build_zluda_windows.build_stamp()
    assert stamp.startswith(f"ZLUDA {build_zluda_windows.ZLUDA_COMMIT}")
    for p in sorted(build_zluda_windows.PATCH_DIR.glob("0*.patch")):
        assert p.name in stamp
    assert "bc/zluda_ptx_impl.bc" in stamp


def test_the_shared_memory_patch_has_what_the_hardware_test_relies_on():
    """The hardware test launches the translator's kernels as their variants by setting
    ZLUDA_SHARED_MEMORY_LIMIT and counts one only if ZLUDA logged the launch; 1.1.9 shipped a draft
    of the patch with neither, and every such check failed by construction."""
    patch = (build_zluda_windows.PATCH_DIR / "0003-shared-memory-in-global-memory.patch").read_text()
    for needed in ("ZLUDA_SHARED_MEMORY_LIMIT", '"status":"shared_in_global_launch"',
                   '"status":"shared_in_global_unusable"', '"status":"shared_in_global_error"',
                   "hipStreamIsCapturing", '.arg("--shared-in-global")', "ZLUDA_CHECK_LAUNCHES",
                   '"status":"launching"', '"status":"launch_fault"', '"arguments":[', '"status":"crash"'):
        assert needed in patch, needed


def test_cross_stream_waits_are_done_on_the_host_except_in_a_capture():
    patch = (build_zluda_windows.PATCH_DIR / "0004-cross-stream-event-waits.patch").read_text()
    assert "hipEventSynchronize(event)" in patch and "hipStreamIsCapturing" in patch
    assert "hipStreamWaitEvent(stream, event, flags)" in patch          # still there for captures
    # 1.1.14 waited on the host for events recorded during a capture too: every audio model failed
    assert "recorded_in_capture(event)" in patch and "note_record(event, stream);" in patch


def test_large_modules_are_translated_kernel_by_kernel():
    """TensorRT's 644-kernel library, translated whole, did not finish loading in 15 minutes."""
    patch = (build_zluda_windows.PATCH_DIR / "0005-large-modules-kernel-by-kernel.patch").read_text()
    for needed in ("LAZY_SASS_BYTES", '&["--only", kernel]', "lazy_modules", "compile_translated"):
        assert needed in patch, needed
    assert '"during"' in (build_zluda_windows.PATCH_DIR / "0006-crash-report-names-the-call.patch").read_text()


def test_a_capture_joined_by_other_streams_is_put_on_one_stream():
    """hipStreamEndCapture overflowed the stack for TensorRT's seven-stream capture (RX 9070 XT)."""
    patch = (build_zluda_windows.PATCH_DIR / "0007-captures-on-one-stream.patch").read_text()
    for needed in ("fn join_capture", "fn effective", "fn capture_origin", "fn record_on",
                   "let stream = super::stream::effective(stream);",
                   "let stream = crate::r#impl::stream::effective(stream);"):
        assert needed in patch, needed
    # the host-side wait of 0004 is gone: it was not the cause, and it invalidated captures in 1.1.14
    assert any(l.startswith("-") and "hipEventSynchronize(event)" in l for l in patch.splitlines())


def test_a_given_folder_is_used_only_if_built_from_these_patches(tmp_path):
    good = _fake_zluda(tmp_path / "good", build_zluda_windows.build_stamp())
    folder, how = zluda_fetch.locate(tmp_path, zluda=str(good), allow_build=False, allow_download=False)
    assert folder == good and "given" in how
    stale = _fake_zluda(tmp_path / "stale", "ZLUDA something else\n")
    with pytest.raises(zluda_fetch.ZludaError, match="other patches"):
        zluda_fetch.locate(tmp_path, zluda=str(stale), allow_build=False, allow_download=False)
    folder, how = zluda_fetch.locate(tmp_path, zluda=str(stale), allow_build=False, allow_download=False,
                                     accept_mismatch=True)
    assert folder == stale and "not verified" in how
    with pytest.raises(zluda_fetch.ZludaError, match="lacks"):
        zluda_fetch.locate(tmp_path, zluda=str(tmp_path), allow_build=False, allow_download=False)


def test_an_earlier_matching_build_is_reused_without_downloading(tmp_path):
    _fake_zluda(tmp_path / "zluda-build" / "zluda", build_zluda_windows.build_stamp())
    folder, how = zluda_fetch.locate(tmp_path, allow_build=False, allow_download=False)
    assert folder == tmp_path / "zluda-build" / "zluda" and how == "earlier local build"
    (folder / "_build.txt").write_text("old\n", encoding="utf-8")
    with pytest.raises(zluda_fetch.ZludaError, match="building was turned off"):
        zluda_fetch.locate(tmp_path, allow_build=False, allow_download=False)


def test_the_ci_artifact_zip_that_wraps_the_release_asset_unpacks(tmp_path):
    src = _fake_zluda(tmp_path / "src", build_zluda_windows.build_stamp())
    asset = tmp_path / zluda_fetch.ASSET
    with zipfile.ZipFile(asset, "w") as z:
        for f in src.iterdir():
            z.write(f, f.name)
    artifact = tmp_path / "artifact.zip"
    with zipfile.ZipFile(artifact, "w") as z:
        z.write(asset, zluda_fetch.ASSET)
        z.writestr(zluda_fetch.ASSET + ".sha256", "x  " + zluda_fetch.ASSET)
    for given in (asset, artifact):
        folder, _how = zluda_fetch.locate(tmp_path / "work", zluda_zip=str(given), allow_build=False,
                                          allow_download=False)
        assert (folder / "nvcuda.dll").is_file()


def test_gpu_counter_summary(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text(
        '"(PDH-CSV 4.0)","\\\\PC\\GPU Adapter Memory(luid_0x0_0x1_phys_0)\\Dedicated Usage",'
        '"\\\\PC\\GPU Engine(pid_1_luid_0x0_0x1_phys_0_eng_0_engtype_3D)\\Utilization Percentage",'
        '"\\\\PC\\GPU Engine(pid_2_luid_0x0_0x1_phys_0_eng_0_engtype_3D)\\Utilization Percentage",'
        '"\\\\PC\\GPU Engine(pid_2_luid_0x0_0x1_phys_0_eng_1_engtype_Compute_0)\\Utilization Percentage"\n'
        '"t1","1048576","30","20","5"\n"t2","3145728"," ","40","80"\n', encoding="utf-8")
    s = gpu_monitor.summarise(csv)
    assert s["samples"] == 2
    assert s["peak_dedicated_vram_mib"] == {"0x0_0x1": 3.0}
    assert s["engine_utilisation_percent"]["3D"] == {"mean": 45.0, "peak": 50.0}
    assert s["engine_utilisation_percent"]["Compute_0"] == {"mean": 42.5, "peak": 80.0}


def test_a_partial_video_rerun_keeps_the_other_results():
    names = [name for _k, name, _e, _a in video_matrix.CONFIGS]
    prev = {"runs": [{"name": names[0], "ok": False}, {"name": names[1], "ok": True}],
            "app_engine": [{"name": "app"}], "stacks": [{"name": "stack"}]}
    new = {"runs": [{"name": names[0], "ok": True}], "app_engine": [], "stacks": []}
    merged = video_matrix.merge(prev, new, {names[0]})
    assert [(r["name"], r["ok"]) for r in merged["runs"]] == [(names[0], True), (names[1], True)]
    assert merged["app_engine"] == prev["app_engine"] and merged["stacks"] == prev["stacks"]
    merged = video_matrix.merge(prev, {"runs": [], "app_engine": [{"name": "new"}]}, {"app"})
    assert merged["app_engine"] == [{"name": "new"}] and len(merged["runs"]) == 2


def test_archive_leaves_out_images_and_binaries_and_redacts_the_user(tmp_path, monkeypatch):
    monkeypatch.setenv("USERNAME", "zelda")
    monkeypatch.setenv("COMPUTERNAME", "DESKTOP-Q1")
    home = str(Path.home())
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "a.log").write_text(f"{home}/x zelda DESKTOP-Q1 zeldas\n", encoding="utf-8")
    (tmp_path / "part_c").mkdir()
    (tmp_path / "part_c" / "face.ppm").write_bytes(b"P6")
    (tmp_path / "part_c" / "engine.dll").write_bytes(b"MZ")
    (tmp_path / "maxine").mkdir()
    (tmp_path / "maxine" / "secret.json").write_text("{}", encoding="utf-8")
    (tmp_path / "report.md").write_text("# r\n", encoding="utf-8")
    with zipfile.ZipFile(amd_validation.write_archive(tmp_path)) as z:
        names = set(z.namelist())
        log = z.read("logs/a.log").decode()
    assert names == {"report.md", "logs/a.log"}
    assert "zelda " not in log and "DESKTOP-Q1" not in log and home not in log
    assert "zeldas" in log          # whole words only


def test_finished_parts_are_skipped_when_run_again(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, log, timeout=None):
        args = [str(c) for c in cmd]
        calls.append("windows-hw-test" if "windows-hw-test" in args else Path(args[1]).name)
        work = tmp_path / "part_a_work" / "results"
        work.mkdir(parents=True, exist_ok=True)
        (work / "results.json").write_text(json.dumps({"simulated": True, "kernels": [{"status": "ok"}]}))
        return 0

    monkeypatch.setattr(amd_validation, "run", fake_run)
    monkeypatch.setattr(amd_validation, "translator_selftest", lambda cache: {"ok": True, "status": "translated"})
    argv = ["amd_validation.py", "--simulate", "--dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert amd_validation.main() == 0
    assert calls == ["windows-hw-test"]
    assert amd_validation.main() == 0
    assert calls == ["windows-hw-test"]                    # resumed: part A not repeated
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "earlier run" in report and "--rerun a" in report
    monkeypatch.setattr(sys, "argv", argv + ["--rerun", "a"])
    assert amd_validation.main() == 0
    assert calls == ["windows-hw-test"] * 2
    # a hardware run never reuses a simulated result
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["simulate"] is True and state["stages"]["part_a"]["done"]


def test_app_launcher_points_the_app_at_the_test_folders(tmp_path):
    import run_app_with_zluda as launcher
    (tmp_path / "maxine" / "afx-ampere" / "models").mkdir(parents=True)
    (tmp_path / "video" / "vfx" / "models").mkdir(parents=True)
    env = launcher.app_env(tmp_path, Path("nvdisasm.exe"))
    assert env["ZLUDA_CC"] == "8.6" and env["SASSLIFT_NVDISASM"] == "nvdisasm.exe"
    # the pinned translator executable as ZLUDA's load-time hook: `<exe> translate --stdin`
    assert env["ZLUDA_SASS_TRANSLATOR"] == "translate"
    assert Path(env["ZLUDA_SASS_PYTHON"]).name == "sasslift.exe" and Path(env["ZLUDA_SASS_PYTHON"]).is_file()
    assert env["OPENBROADCAST_NVIDIA_AFX"] == str(tmp_path / "maxine" / "afx-ampere")
    assert env["OPENBROADCAST_NVIDIA_VFX"] == str(tmp_path / "video" / "vfx")
    assert "OPENBROADCAST_NVIDIA_AR" not in env          # not downloaded: not pointed at
    from openbroadcast.nvidia import afx_runtime_dir, vfx_runtime_dir
    import os
    os.environ.update({k: v for k, v in env.items() if k.startswith("OPENBROADCAST_NVIDIA")})
    try:
        assert afx_runtime_dir(None) == tmp_path / "maxine" / "afx-ampere"
        assert vfx_runtime_dir("") == tmp_path / "video" / "vfx"
    finally:
        for k in ("OPENBROADCAST_NVIDIA_AFX", "OPENBROADCAST_NVIDIA_VFX"):
            os.environ.pop(k, None)


def test_harness_download_is_checked_against_its_published_hash(tmp_path, monkeypatch):
    import hashlib
    import io
    work = tmp_path / "src"
    work.mkdir()
    for n in ("vfx_harness.exe", "ar_harness.exe"):
        (work / n).write_bytes(n.encode())
    sums = "".join(f"{hashlib.sha256((work / n).read_bytes()).hexdigest()}  {n}\n"
                   for n in ("vfx_harness.exe", "ar_harness.exe"))
    archive = tmp_path / video_matrix.HARNESS_ASSET
    with zipfile.ZipFile(archive, "w") as z:
        for n in ("vfx_harness.exe", "ar_harness.exe"):
            z.write(work / n, n)
        z.writestr("SHA256SUMS", sums)
    good = hashlib.sha256(archive.read_bytes()).hexdigest()
    published = {"hash": good}
    release = [{"assets": [{"name": video_matrix.HARNESS_ASSET, "browser_download_url": "https://example.invalid/h.zip"},
                           {"name": video_matrix.HARNESS_ASSET + ".sha256", "browser_download_url": "https://example.invalid/h.zip.sha256"}]}]

    def urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        body = json.dumps(release).encode() if "api.github.com" in url else \
            f"{published['hash']}  {video_matrix.HARNESS_ASSET}\n".encode()
        return io.BytesIO(body)

    def fetch(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read_bytes())
        return dest

    monkeypatch.setattr(video_matrix, "_compiler", lambda: None)
    monkeypatch.setattr(video_matrix.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(video_matrix, "fetch", fetch)
    found = video_matrix.harnesses(tmp_path / "ok", "")
    assert found["vfx"].read_bytes() == b"vfx_harness.exe"
    published["hash"] = "0" * 64
    with pytest.raises(SystemExit, match="does not match the published"):
        video_matrix.harnesses(tmp_path / "bad", "")
    assert not (tmp_path / "bad" / "harness" / video_matrix.HARNESS_ASSET).exists()


def test_zluda_build_never_writes_its_output_over_its_source(tmp_path):
    """Windows paths are case-insensitive: <dir>\\ZLUDA and <dir>\\zluda are one folder, and an earlier
    layout cleared its output by deleting the source checkout."""
    src, out = build_zluda_windows.layout(tmp_path)
    assert str(src).lower() != str(out).lower()
    assert out.resolve() not in src.resolve().parents and src.resolve() not in out.resolve().parents
    # a checkout left at the old place is moved, not deleted
    legacy = tmp_path / "ZLUDA"
    (legacy / ".git").mkdir(parents=True)
    (legacy / "keep.txt").write_text("source")
    build_zluda_windows.migrate_legacy_checkout(tmp_path, src)
    assert (src / "keep.txt").read_text() == "source" and not legacy.exists()
    # the output is cleared (read-only files too), but a checkout in its place never is
    out.mkdir()
    ro = out / "nvcuda.dll"
    ro.write_bytes(b"MZ")
    ro.chmod(0o444)
    build_zluda_windows.remove_output(out)
    assert not out.exists()
    (out / ".git").mkdir(parents=True)
    with pytest.raises(SystemExit, match="Git checkout"):
        build_zluda_windows.remove_output(out)
    assert (out / ".git").exists()


def test_build_stamp_ignores_line_endings_of_the_checkout(tmp_path):
    """Git on Windows can check the patches out with CRLF: the stamp of a CI build must still match
    the user's checkout, whatever its line-ending setting."""
    for crlf, d in ((False, tmp_path / "lf"), (True, tmp_path / "crlf")):
        (d / "bc").mkdir(parents=True)
        text = b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        (d / "0001-x.patch").write_bytes(text.replace(b"\n", b"\r\n") if crlf else text)
        (d / "bc" / "lib.bc").write_bytes(b"BC\xc0\xde\r\n")     # binary: hashed as is
    assert build_zluda_windows.build_stamp(tmp_path / "lf") == build_zluda_windows.build_stamp(tmp_path / "crlf")


def test_pinned_downloads_reject_anything_else(tmp_path, monkeypatch):
    import hashlib
    import io
    import pins
    good = b"the real installer"
    want = hashlib.sha256(good).hexdigest()
    served = {"body": good}
    monkeypatch.setattr(pins.urllib.request, "urlopen",
                        lambda req, timeout=None: io.BytesIO(served["body"]))
    dest = tmp_path / "dl" / "x.exe"
    assert pins.fetch("https://example.invalid/x.exe", dest, want).read_bytes() == good
    served["body"] = b"something else"
    dest.write_bytes(b"tampered")                       # an existing wrong file is replaced...
    with pytest.raises(pins.PinError, match="does not match the pinned"):
        pins.fetch("https://example.invalid/x.exe", dest, want)   # ...and a wrong download refused
    assert not dest.exists() and not dest.with_suffix(".exe.part").exists()
    # supplied installers are checked the same way
    name = next(iter(pins.INSTALLERS))
    sup = tmp_path / "mine"
    sup.mkdir()
    (sup / name).write_bytes(b"not NVIDIA's file")
    with pytest.raises(pins.PinError, match="supplied"):
        pins.installer(name, tmp_path / "dl", str(sup))


def test_every_pin_is_well_formed():
    import re
    import pins
    for name, (url, size, h) in pins.INSTALLERS.items():
        assert url.startswith(pins.NVIDIA_SDK) and url.endswith("/" + name) and size > 1 << 20
        assert re.fullmatch(r"[0-9a-f]{64}", h)
    assert re.fullmatch(r"[0-9a-f]{40}", pins.AFX_SAMPLE_COMMIT)
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in pins.AFX_SAMPLE_FILES.values())
    assert pins.TRT_WHEEL[1].endswith(pins.TRT_WHEEL[0]) and re.fullmatch(r"[0-9a-f]{64}", pins.TRT_WHEEL[2])


def test_virtual_camera_registers_only_from_program_files(tmp_path, monkeypatch):
    from openbroadcast.platform import vcam_install
    pf = tmp_path / "Program Files"
    user = tmp_path / "Users" / "me" / "AppData" / "Local" / "Programs"
    for d in (pf, user):
        d.mkdir(parents=True)
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("ProgramW6432", raising=False)
    assert vcam_install.protected_location(pf / "OpenBroadcast" / "_internal" / "vcam" / "x.dll")
    assert not vcam_install.protected_location(user / "OpenBroadcast" / "_internal" / "vcam" / "x.dll")
    assert not vcam_install.protected_location(tmp_path / "Program Files Evil" / "x.dll")


def test_extracted_runtime_folders_are_tied_to_the_pinned_installer(tmp_path):
    import pins
    name = next(iter(pins.INSTALLERS))
    calls = []

    def unpack(d):
        calls.append(d)
        (d / "bin").mkdir(parents=True)
        (d / "bin" / "x.dll").write_bytes(b"MZ")

    folder = tmp_path / "rt"
    pins.extracted(folder, "bin/x.dll", tmp_path / "i.exe", name, unpack)
    pins.extracted(folder, "bin/x.dll", tmp_path / "i.exe", name, unpack)
    assert len(calls) == 1                                   # reused while the marker matches
    (folder / ".openbroadcast-source").write_text("0" * 64 + "  something else\n")
    pins.extracted(folder, "bin/x.dll", tmp_path / "i.exe", name, unpack)
    assert len(calls) == 2                                   # unpacked again otherwise


def test_archive_redacts_the_input_photo_path(tmp_path):
    (tmp_path / "logs").mkdir()
    photo = r"D:\Pictures\holiday\me.jpg"
    (tmp_path / "logs" / "c.log").write_text(f"reading {photo} and D:/Pictures/holiday/me.jpg\n", encoding="utf-8")
    with zipfile.ZipFile(amd_validation.write_archive(tmp_path, (photo,))) as z:
        log = z.read("logs/c.log").decode()
    assert "holiday" not in log and log.count("<redacted>") == 2


