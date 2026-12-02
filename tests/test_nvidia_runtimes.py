"""Finding, verifying and installing NVIDIA's runtimes (openbroadcast/setup/nvidia_runtimes.py), with
stand-in files: no NVIDIA file is used or needed."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import sys
import threading
import zipfile
from pathlib import Path

import pytest

from openbroadcast.setup import components
from openbroadcast.setup import nvidia_runtimes as nvrt

ROOT = Path(__file__).resolve().parents[1]
FILES = {"NVVideoEffects.dll": b"main library v1", "NVCVImage.dll": b"image library",
         "models/SR_2x_con_86.engine.trtpkg": b"model a", "models/AR-con-86.engine.trtpkg": b"model b"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """A manifest for a made-up Video Effects build, and a private data folder."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    man = {"vfx": [{"version": "9.9.9", "build": "Ampere", "main": "NVVideoEffects.dll",
                    "installer": {"name": "vfx.exe", "url": "http://127.0.0.1:9/vfx.exe", "size": 1, "sha256": "0" * 64},
                    "files": {k: [_sha(v), len(v)] for k, v in FILES.items()}}],
           "afx": [{"version": "1", "build": "Ampere", "main": "NVAudioEffects.dll", "installer": {}, "files": {}}],
           "ar": [{"version": "1", "build": "Ampere", "main": "nvARPose.dll", "installer": {}, "files": {}}]}
    monkeypatch.setattr(nvrt, "manifest", lambda: man)
    monkeypatch.setattr(nvrt, "_user_folders", lambda: [tmp_path / "user" / "Downloads"])
    monkeypatch.setattr(nvrt, "_drives", lambda: [tmp_path / "drive"])
    for v in list(nvrt.NVIDIA_ENV.values()) + list(nvrt.APP_ENV.values()) + ["ProgramFiles", "ProgramW6432"]:
        monkeypatch.delenv(v, raising=False)
    return man


def _runtime(folder: Path, files=FILES) -> Path:
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    return folder


def test_a_complete_pinned_runtime_is_verified(fake, tmp_path):
    v = nvrt.verify("vfx", _runtime(tmp_path / "rt"))
    assert v.status == nvrt.VERIFIED and v.usable and v.version == "9.9.9" and v.build == "Ampere"
    assert not v.missing and not v.missing_models and not v.mismatched


def test_a_missing_model_leaves_it_verified_but_says_so(fake, tmp_path):
    rt = _runtime(tmp_path / "rt")
    (rt / "models" / "AR-con-86.engine.trtpkg").unlink()
    v = nvrt.verify("vfx", rt)
    assert v.status == nvrt.VERIFIED and v.missing_models == ["AR-con-86.engine.trtpkg"]


def test_a_changed_file_is_reported_as_modified_and_not_used(fake, tmp_path):
    rt = _runtime(tmp_path / "rt")
    (rt / "models" / "SR_2x_con_86.engine.trtpkg").write_bytes(b"model A")     # same size, other bytes
    v = nvrt.verify("vfx", rt)
    assert v.status == nvrt.MODIFIED and not v.usable
    assert v.mismatched == ["models/SR_2x_con_86.engine.trtpkg"] and "differ" in v.detail


def test_a_missing_library_makes_it_incomplete(fake, tmp_path):
    rt = _runtime(tmp_path / "rt")
    (rt / "NVCVImage.dll").unlink()
    v = nvrt.verify("vfx", rt)
    assert v.status == nvrt.INCOMPLETE and v.missing == ["NVCVImage.dll"] and not v.usable


@pytest.mark.skipif(sys.platform == "win32", reason="checks the non-Windows answer")
def test_an_unknown_build_is_not_used_without_nvidias_signature(fake, tmp_path):
    rt = _runtime(tmp_path / "rt", {**FILES, "NVVideoEffects.dll": b"some other build"})
    v = nvrt.verify("vfx", rt)
    assert v.status == nvrt.UNKNOWN and not v.usable and "not a pinned NVIDIA build" in v.detail


def test_an_unknown_build_is_not_used_even_with_nvidias_signature(fake, tmp_path, monkeypatch):
    """Only the main library's signature could be checked; the other libraries in the folder could
    be anything (a planted cuBLAS, say), so a build that is not pinned is reported and not used."""
    monkeypatch.setattr(nvrt, "_nvidia_signed", lambda p: (True, "signature Valid"))
    rt = _runtime(tmp_path / "rt", {**FILES, "NVVideoEffects.dll": b"a newer build"})
    v = nvrt.verify("vfx", rt)
    assert v.status == nvrt.SIGNED and not v.usable and "not one of the NVIDIA builds" in v.detail


def test_hashes_are_remembered_until_a_file_changes(fake, tmp_path):
    rt = _runtime(tmp_path / "rt")
    calls = []
    nvrt.verify("vfx", rt, progress=lambda w, n, t: calls.append(w))
    first = len(calls)
    assert first >= len(FILES)
    calls.clear()
    assert nvrt.verify("vfx", rt, progress=lambda w, n, t: calls.append(w)).status == nvrt.VERIFIED
    assert calls == []                                       # nothing hashed again
    p = rt / "NVCVImage.dll"
    p.write_bytes(b"image librarx")                          # same size; the modification time moves
    os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns + 10_000_000))
    v = nvrt.verify("vfx", rt, progress=lambda w, n, t: calls.append(w))
    assert v.status == nvrt.MODIFIED and v.mismatched == ["NVCVImage.dll"] and calls


def test_candidates_cover_settings_variables_test_layouts_and_user_folders(fake, tmp_path, monkeypatch):
    chosen = _runtime(tmp_path / "chosen")
    env = _runtime(tmp_path / "env")
    layout = _runtime(tmp_path / "drive" / "maxine" / "video" / "vfx")
    deep = _runtime(tmp_path / "user" / "Downloads" / "nvidia" / "vfx-0.7.6")
    (tmp_path / "user" / "Downloads" / "empty" / "models").mkdir(parents=True)   # no library: not a runtime
    monkeypatch.setenv("NV_VIDEO_EFFECTS_PATH", str(env))
    monkeypatch.setenv("OPENBROADCAST_NVIDIA_VFX", str(env))                    # the same folder twice
    found = nvrt.candidates("vfx", {"nvidia_vfx_dir": str(chosen)})
    assert found == [chosen, env, layout, deep]
    assert nvrt.candidates("vfx", {}, search_user_folders=False) == [env, layout]


def test_a_runtime_copied_to_a_drive_root_or_a_usb_drive_is_found(fake, tmp_path, monkeypatch):
    """A runtime installed by NVIDIA's installer on a PC with an NVIDIA GPU and brought over, as
    docs/nvidia-runtimes.md describes: no folder to choose."""
    usb = tmp_path / "usb"
    monkeypatch.setattr(nvrt, "_removable_drives", lambda: [usb])
    at_root = _runtime(tmp_path / "drive" / "NVIDIA Video Effects")
    on_usb = _runtime(usb / "from the RTX PC" / "NVIDIA Video Effects")
    deep = _runtime(usb / "a" / "b" / "c" / "NVIDIA Video Effects")             # too deep for a USB drive
    found = nvrt.candidates("vfx")
    assert at_root in found and on_usb in found and deep not in found
    assert on_usb not in nvrt.candidates("vfx", search_user_folders=False)
    v = nvrt.best("vfx")
    assert v.status == nvrt.VERIFIED
    v = nvrt.secure("vfx", v)                     # a USB drive is not a protected folder: copied
    assert Path(v.path) == nvrt.private_dir("vfx").resolve()


def test_best_prefers_a_verified_runtime_over_a_modified_one(fake, tmp_path, monkeypatch):
    bad = _runtime(tmp_path / "bad", {**FILES, "NVCVImage.dll": b"image librarY"})
    good = _runtime(tmp_path / "drive" / "maxine" / "video" / "vfx")
    v = nvrt.best("vfx", {"nvidia_vfx_dir": str(bad)})
    assert v.status == nvrt.VERIFIED and Path(v.path) == good
    assert nvrt.best("ar", {}) is None


def test_protected_locations(fake, tmp_path, monkeypatch):
    from openbroadcast.core.paths import data_dir
    from openbroadcast.nvidia import trusted_location
    monkeypatch.setenv("ProgramW6432", str(tmp_path / "pf"))
    assert trusted_location(data_dir() / "runtimes" / "afx")
    assert trusted_location(tmp_path / "pf" / "NVIDIA Corporation" / "NVIDIA AR SDK")
    assert not trusted_location(tmp_path / "drive" / "maxine" / "afx-ampere")
    assert not trusted_location(tmp_path / "pf" / "Other Vendor" / "runtime")  # only NVIDIA's own folder
    assert not trusted_location(tmp_path / "pf-other")                       # a prefix is not a parent
    assert not trusted_location(data_dir().parent / (data_dir().name + "-evil"))


def test_runtimes_outside_protected_folders_are_not_loaded(fake, tmp_path, monkeypatch):
    """A folder from the settings is used only where no other user can change it; the message says
    why and how to fix it. A folder named in the environment is used as given."""
    from openbroadcast.core.paths import data_dir
    from openbroadcast.nvidia import afx_runtime_dir, runtime_problem
    outside = tmp_path / "drive" / "maxine" / "afx-ampere"
    (outside / "models").mkdir(parents=True)
    inside = data_dir() / "runtimes" / "afx"
    (inside / "models").mkdir(parents=True)
    assert afx_runtime_dir(str(outside)) is None
    assert "can be changed by other users" in runtime_problem(str(outside), "Audio Effects")
    assert afx_runtime_dir(str(inside)) == inside.resolve()
    monkeypatch.setenv("OPENBROADCAST_NVIDIA_AFX", str(outside))
    assert afx_runtime_dir(None) == outside


def _link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as e:          # Windows without the symlink privilege
        pytest.skip(f"cannot create a directory link here: {e}")


def test_a_link_in_an_unprotected_folder_is_resolved_before_anything_is_loaded(fake, tmp_path):
    """Another user who can change C:\\maxine could point a junction there at the user's own copy
    (so that the check passes) and re-point it at their DLLs before the worker loads them. The
    resolved folder is what is returned, saved and loaded, so re-pointing the link changes
    nothing; and the worker refuses any folder that is not protected, whoever asked."""
    from openbroadcast.core.paths import data_dir
    from openbroadcast.nvidia import afx_runtime_dir, checked_runtime
    mine = data_dir() / "runtimes" / "afx"
    (mine / "models").mkdir(parents=True)
    evil = tmp_path / "evil"
    (evil / "models").mkdir(parents=True)
    link = tmp_path / "drive" / "maxine" / "afx-ampere"
    _link(link, mine)
    got = afx_runtime_dir(str(link))
    assert got == mine.resolve() and got != link
    link.unlink()                                         # re-pointed after the check
    _link(link, evil)
    assert got == mine.resolve() and checked_runtime("afx", str(got)) == mine.resolve()
    with pytest.raises(ValueError, match="another user"):
        checked_runtime("afx", str(link))
    with pytest.raises(ValueError, match="another user"):
        checked_runtime("afx", str(evil))


def test_secure_returns_the_resolved_folder_for_a_link_to_a_protected_one(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("ProgramW6432", str(tmp_path / "pf"))
    installed = _runtime(tmp_path / "pf" / nvrt.PROGRAM_FILES["vfx"])
    link = tmp_path / "drive" / "maxine" / "video" / "vfx"
    _link(link, installed)
    v = nvrt.secure("vfx", nvrt.verify("vfx", link))
    assert Path(v.path) == installed.resolve() and v.usable
    assert not nvrt.private_dir("vfx").exists()


def test_the_worker_refuses_a_folder_that_is_not_protected(fake, tmp_path, monkeypatch):
    from openbroadcast.nvidia.worker import server
    monkeypatch.delenv(server.FAKE_ENV, raising=False)
    (tmp_path / "planted" / "models").mkdir(parents=True)
    for kind in ("afx", "vfx", "ar"):
        with pytest.raises(ValueError, match="another user"):
            server._make(kind, {"runtime": str(tmp_path / "planted"), "effect_id": "denoiser"})


def test_secure_copies_exactly_the_pinned_files_into_the_private_folder(fake, tmp_path):
    planted = _runtime(tmp_path / "drive" / "maxine" / "video" / "vfx")
    (planted / "cublas64_12.dll").write_bytes(b"not in NVIDIA's build")     # an extra library
    (planted / "ThirdPartyLicenses.txt").write_text("NVIDIA's notices")
    v = nvrt.secure("vfx", nvrt.verify("vfx", planted))
    dest = nvrt.private_dir("vfx")
    assert v.status == nvrt.VERIFIED and Path(v.path) == dest
    copied = sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file())
    assert copied == sorted([*FILES, "ThirdPartyLicenses.txt", ".openbroadcast-source"])
    assert not (dest / "cublas64_12.dll").exists()


def test_secure_refuses_a_file_changed_after_it_was_checked(fake, tmp_path):
    planted = _runtime(tmp_path / "drive" / "maxine" / "video" / "vfx")
    v = nvrt.verify("vfx", planted)
    p = planted / "NVCVImage.dll"
    p.write_bytes(b"image librarX")                      # same size, swapped after the check
    os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns))
    with pytest.raises(IOError, match="changed after it was checked"):
        nvrt.secure("vfx", v)
    assert not nvrt.private_dir("vfx").exists()
    assert not nvrt.private_dir("vfx").with_name("vfx.copying").exists()


def test_secure_leaves_protected_and_unusable_runtimes_alone(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("ProgramW6432", str(tmp_path / "pf"))
    installed = _runtime(tmp_path / "pf" / nvrt.PROGRAM_FILES["vfx"])
    v = nvrt.verify("vfx", installed)
    assert Path(nvrt.secure("vfx", v).path) == installed.resolve()          # used where it is
    bad = _runtime(tmp_path / "bad", {**FILES, "NVCVImage.dll": b"image librarY"})
    vb = nvrt.verify("vfx", bad)
    assert nvrt.secure("vfx", vb) is vb and not nvrt.private_dir("vfx").exists()


def test_the_audio_effects_installer_is_not_offered_on_other_gpus(monkeypatch):
    monkeypatch.setattr(nvrt.sys, "platform", "win32")
    assert nvrt.installable("afx", "nvidia") == (True, "")
    ok, why = nvrt.installable("afx", "amd")
    assert not ok and "RTX" in why and "does not work around" in why
    assert nvrt.installable("vfx", "amd")[0] and nvrt.installable("ar", "amd")[0]


def test_install_refuses_a_gated_installer_without_downloading(monkeypatch):
    monkeypatch.setattr(nvrt.sys, "platform", "win32")
    monkeypatch.setattr(nvrt, "fetch_installer", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(RuntimeError, match="RTX"):
        nvrt.install("afx", "amd")


def test_install_runs_nvidias_installer_then_finds_what_it_installed(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(nvrt.sys, "platform", "win32")
    exe = tmp_path / "dl" / "vfx.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"installer")
    pf = tmp_path / "pf"
    ran = []

    def run(path):                       # stands in for NVIDIA's installer: puts the files in place
        ran.append(path)
        _runtime(pf / nvrt.PROGRAM_FILES["vfx"])
        return 0
    monkeypatch.setattr(nvrt, "fetch_installer", lambda *a, **k: exe)
    monkeypatch.setattr(nvrt, "run_installer", run)
    monkeypatch.setattr(nvrt, "_registry_dirs", lambda kind: [])      # the stand-in writes no registry
    monkeypatch.setenv("ProgramW6432", str(pf))
    v = nvrt.install("vfx", "amd")
    assert ran == [exe] and v.status == nvrt.VERIFIED
    assert Path(v.path) == (pf / nvrt.PROGRAM_FILES["vfx"]).resolve()
    assert not exe.exists()                                  # installed: the installer is not kept


class _Zip(http.server.BaseHTTPRequestHandler):
    payload = b""
    hits = 0

    def do_GET(self):  # noqa: N802
        _Zip.hits += 1
        self.send_response(200)
        self.send_header("Content-Length", str(len(_Zip.payload)))
        self.end_headers()
        self.wfile.write(_Zip.payload)

    def log_message(self, *a):
        pass


def test_nvdisasm_is_downloaded_checked_and_only_its_tool_and_licence_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    bio = io.BytesIO()
    top = "cuda_nvdisasm-windows-x86_64-12.6.77-archive"
    with zipfile.ZipFile(bio, "w") as z:
        z.writestr(f"{top}/LICENSE", "CUDA EULA")
        z.writestr(f"{top}/bin/nvdisasm.exe", "MZ tool")
        z.writestr(f"{top}/bin/other.dll", "not wanted")
        z.writestr("../escape.txt", "never written")
    _Zip.payload, _Zip.hits = bio.getvalue(), 0
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Zip)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        d = components.Download("nvd.zip", f"http://127.0.0.1:{srv.server_address[1]}/nvd.zip",
                                _sha(_Zip.payload), len(_Zip.payload), "CUDA EULA")
        exe = nvrt.install_nvdisasm(d=d)
        assert exe.read_text() == "MZ tool" and (exe.parent.parent / "LICENSE").read_text() == "CUDA EULA"
        assert sorted(p.name for p in nvrt.nvdisasm_dir().rglob("*") if p.is_file()) == \
            [".openbroadcast-source", "LICENSE", "nvdisasm.exe"]
        assert not (tmp_path / "escape.txt").exists() and not (components.downloads_dir() / "nvd.zip").exists()
        assert nvrt.install_nvdisasm(d=d) == exe and _Zip.hits == 1          # already there
        from openbroadcast.nvidia import runtime_env
        if sys.platform == "win32":
            assert runtime_env.nvdisasm_path({}) == exe
    finally:
        srv.shutdown()


def test_the_shipped_manifest_matches_the_pinned_installers():
    sys.path.insert(0, str(ROOT / "compat"))
    import pins
    data = json.loads((ROOT / "openbroadcast" / "setup" / "nvidia_runtimes.json").read_text(encoding="utf-8"))
    assert set(data["runtimes"]) == {"afx", "vfx", "ar"}
    for kind, builds in data["runtimes"].items():
        for b in builds:
            assert b["main"] in b["files"]
            assert ("installer" in b) != ("ngc" in b)                 # one way NVIDIA distributes it
            if "installer" in b:
                inst = b["installer"]
                assert pins.INSTALLERS[inst["name"]] == (inst["url"], inst["size"], inst["sha256"])
                assert inst["url"].startswith("https://international.download.nvidia.com/")
            else:                                                     # NVIDIA's NGC catalog
                n = b["ngc"]
                assert n["package"]["path"].startswith("/v2/org/nvidia/team/maxine/resources/")
                assert n["package"]["path"].endswith("/" + n["package"]["name"])
                assert len(n["package"]["sha256"]) == 64 and n["package"]["size"] > 0
                assert set(n["members"]) | set(n["models"]) == set(b["files"])   # every file has a source
                assert all(p.startswith("/v2/org/nvidia/team/maxine/models/") for p in n["models"].values())
                assert n["licence"]["file"] in n["docs"] and n["licence"]["id"]
            for name, (sha, size) in b["files"].items():
                assert len(sha) == 64 and int(sha, 16) >= 0 and size > 0 and ".." not in name
            assert any(n.startswith("models/") for n in b["files"])
    assert not list((ROOT / "openbroadcast").rglob("*.trtpkg"))           # hashes only, no NVIDIA files


def test_the_bundled_cpp_runtime_is_loaded_only_when_windows_lacks_it(tmp_path):
    """NVIDIA's libraries import msvcp140.dll. Windows has it only with the Visual C++
    Redistributable; otherwise the copy the installed app carries is used."""
    from openbroadcast.nvidia import cpp_runtime_to_load
    system, bundle = tmp_path / "System32", tmp_path / "_internal"
    system.mkdir()
    bundle.mkdir()
    (bundle / "msvcp140.dll").write_bytes(b"MZ")
    assert cpp_runtime_to_load(system, bundle) == [bundle / "msvcp140.dll"]
    (system / "msvcp140.dll").write_bytes(b"MZ")
    assert cpp_runtime_to_load(system, bundle) == []                  # Windows' own is used
    assert cpp_runtime_to_load(tmp_path / "none", None) == []         # not the installed app


@pytest.mark.parametrize("module, cls, arg", [("vfx", "NvVFX", "rt"), ("ar", "NvAR", "rt"), ("afx", "NvAFX", "rt")])
def test_every_nvidia_library_loads_after_its_dll_search_is_prepared(module, cls, arg, tmp_path, monkeypatch):
    import ctypes
    import importlib
    mod = importlib.import_module(f"openbroadcast.nvidia.{module}")
    order = []
    monkeypatch.setattr(mod, "prepare_dll_search", lambda d: order.append(("prepare", Path(d))))

    def cdll(path, *a, **k):
        order.append(("load", Path(path).name))
        raise OSError("stop here")
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    with pytest.raises(OSError, match="stop here"):
        getattr(mod, cls)(tmp_path / arg)
    assert order[0] == ("prepare", tmp_path / arg) and order[1][0] == "load"


def _symlink(link: Path, target: Path, is_dir: bool = False) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=is_dir)
    except (OSError, NotImplementedError) as e:          # Windows without the symlink privilege
        pytest.skip(f"cannot create a link here: {e}")


def test_links_in_folders_anyone_can_write_are_not_followed(fake, tmp_path, monkeypatch):
    """A link on a USB drive, at a drive root or in the user's folders can point at a network share;
    following it would connect there as the user. Such links are not followed while searching."""
    elsewhere = _runtime(tmp_path / "elsewhere" / "rt")
    usb = tmp_path / "usb"
    monkeypatch.setattr(nvrt, "_removable_drives", lambda: [usb])
    _symlink(tmp_path / "drive" / "NVIDIA Video Effects", elsewhere, is_dir=True)      # a linked folder
    half = _runtime(usb / "copy", {k: v for k, v in FILES.items() if k != "NVVideoEffects.dll"})
    _symlink(half / "NVVideoEffects.dll", elsewhere / "NVVideoEffects.dll")            # a linked library
    _symlink(tmp_path / "user" / "Downloads" / "rt", elsewhere, is_dir=True)
    found = nvrt.candidates("vfx")
    assert found == []
    # the walk itself does not look through a linked library (stat follows it to the share)
    assert list(nvrt._walk(usb, "NVVideoEffects.dll", 2, [100])) == []
    real = _runtime(usb / "real")                                                       # found as before
    assert nvrt.candidates("vfx") == [real]


def test_a_pinned_file_that_is_a_link_is_never_followed(fake, tmp_path):
    rt = _runtime(tmp_path / "rt")
    target = _runtime(tmp_path / "other")
    (rt / "NVCVImage.dll").unlink()
    _symlink(rt / "NVCVImage.dll", target / "NVCVImage.dll")          # same content, through a link
    v = nvrt.verify("vfx", rt)
    assert v.status == nvrt.MODIFIED and v.mismatched == ["NVCVImage.dll"]
    (rt / "NVVideoEffects.dll").unlink()
    _symlink(rt / "NVVideoEffects.dll", target / "NVVideoEffects.dll")
    assert "link" in nvrt.verify("vfx", rt).detail


def test_secure_copies_no_more_than_the_pinned_size(fake, tmp_path, monkeypatch):
    """A file that grows after it was checked (another user may change C:\\maxine) is cut off at its
    pinned size, so it cannot fill the user's drive; oversized or linked licence documents are left."""
    planted = _runtime(tmp_path / "drive" / "maxine" / "video" / "vfx")
    v = nvrt.verify("vfx", planted)
    size = len(FILES["models/SR_2x_con_86.engine.trtpkg"])
    with open(planted / "models" / "SR_2x_con_86.engine.trtpkg", "r+b") as f:
        f.truncate(size + (256 << 20))                                  # sparse: grows by 256 MB
    seen = {}
    real_rmtree = nvrt.shutil.rmtree

    def rmtree(p, *a, **k):
        f = Path(p) / "models" / "SR_2x_con_86.engine.trtpkg"
        if f.exists():
            seen["copied"] = f.stat().st_size
        return real_rmtree(p, *a, **k)
    monkeypatch.setattr(nvrt.shutil, "rmtree", rmtree)
    with pytest.raises(IOError, match="changed after it was checked"):
        nvrt.secure("vfx", v)
    assert seen["copied"] <= size
    (planted / "models" / "SR_2x_con_86.engine.trtpkg").write_bytes(FILES["models/SR_2x_con_86.engine.trtpkg"])
    with open(planted / "EULA.txt", "wb") as f:
        f.truncate(nvrt.LICENCE_LIMIT + 1)                              # too big to be a licence
    _symlink(planted / "ThirdPartyLicenses.txt", tmp_path / "anything.txt")
    v = nvrt.secure("vfx", nvrt.verify("vfx", planted))
    assert v.usable and not (Path(v.path) / "EULA.txt").exists()
    assert not (Path(v.path) / "ThirdPartyLicenses.txt").exists()
