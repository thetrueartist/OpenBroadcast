"""The setup's downloads and detection, against a local web server and stand-in folders."""
from __future__ import annotations

import hashlib
import http.server
import io
import tarfile
import threading
from pathlib import Path

import pytest

from openbroadcast.setup import components as c


class _Handler(http.server.BaseHTTPRequestHandler):
    payload = b""
    honour_range = True
    requests: list = []

    def do_GET(self):  # noqa: N802
        rng = self.headers.get("Range")
        _Handler.requests.append(rng)
        data, status = _Handler.payload, 200
        if rng and _Handler.honour_range:
            start = int(rng.split("=")[1].split("-")[0])
            data, status = data[start:], 206
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Handler.requests = []
    _Handler.honour_range = True
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _tarball(files: dict, top: str = "dist") -> bytes:
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{top}/{name}" if top else name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return bio.getvalue()


def test_download_resumes_and_is_checked(server, tmp_path):
    data = bytes(range(256)) * 4000
    _Handler.payload = data
    d = c.Download("x.bin", f"{server}/x.bin", hashlib.sha256(data).hexdigest(), len(data), "test")
    dest = tmp_path / "x.bin"
    (tmp_path / "x.bin.part").write_bytes(data[:100_000])        # an interrupted earlier download
    seen = []
    assert c.fetch(d, dest, progress=lambda what, n, t: seen.append(n)) == dest
    assert dest.read_bytes() == data and _Handler.requests == ["bytes=100000-"]
    assert seen and max(seen) == len(data)
    assert c.fetch(d, dest) == dest and len(_Handler.requests) == 1   # already there: no request


def test_a_server_that_ignores_ranges_restarts_the_download(server, tmp_path):
    data = b"abc" * 50_000
    _Handler.payload, _Handler.honour_range = data, False
    d = c.Download("y.bin", f"{server}/y.bin", hashlib.sha256(data).hexdigest(), len(data), "test")
    (tmp_path / "y.bin.part").write_bytes(b"garbage")
    assert c.fetch(d, tmp_path / "y.bin").read_bytes() == data


def test_a_download_that_does_not_match_its_pin_is_deleted(server, tmp_path):
    _Handler.payload = b"tampered"
    d = c.Download("z.bin", f"{server}/z.bin", "0" * 64, 8, "test")
    with pytest.raises(IOError, match="does not match"):
        c.fetch(d, tmp_path / "z.bin")
    assert not (tmp_path / "z.bin").exists() and not (tmp_path / "z.bin.part").exists()


def test_a_download_is_cut_off_at_its_pinned_size(server, tmp_path):
    data = b"z" * 300_000
    _Handler.payload = data + b"more than was pinned"
    d = c.Download("big.bin", f"{server}/big.bin", hashlib.sha256(data).hexdigest(), len(data), "test")
    with pytest.raises(IOError, match="larger than the pinned"):
        c.fetch(d, tmp_path / "big.bin")
    assert not (tmp_path / "big.bin").exists() and not (tmp_path / "big.bin.part").exists()


def test_a_finished_download_that_was_not_yet_checked_needs_no_request(server, tmp_path):
    data = b"done" * 10_000
    _Handler.payload = data
    d = c.Download("f.bin", f"{server}/f.bin", hashlib.sha256(data).hexdigest(), len(data), "test")
    (tmp_path / "f.bin.part").write_bytes(data)              # stopped after the last byte, before the check
    assert c.fetch(d, tmp_path / "f.bin").read_bytes() == data and _Handler.requests == []
    (tmp_path / "f.bin").unlink()
    (tmp_path / "f.bin.part").write_bytes(b"x" * len(data))  # full size, wrong bytes: downloaded again
    assert c.fetch(d, tmp_path / "f.bin").read_bytes() == data and _Handler.requests == [None]


def test_cancel_stops_a_download(server, tmp_path):
    _Handler.payload = b"q" * 5_000_000
    d = c.Download("q.bin", f"{server}/q.bin", hashlib.sha256(_Handler.payload).hexdigest(), 5_000_000, "t")
    with pytest.raises(c.Cancelled):
        c.fetch(d, tmp_path / "q.bin", cancelled=lambda: True)


def test_unpack_flattens_the_top_folder_and_refuses_escapes(tmp_path):
    arc = tmp_path / "a.tar.gz"
    arc.write_bytes(_tarball({"bin/amdhip64_7.dll": b"dll", "bin/rocblas.dll": b"r"}))
    dest = c.unpack_tar(arc, tmp_path / "hip")
    assert (dest / "bin" / "amdhip64_7.dll").read_bytes() == b"dll"
    evil = tmp_path / "evil.tar.gz"
    evil.write_bytes(_tarball({"../../outside.txt": b"x"}, top=""))
    with pytest.raises(tarfile.TarError):
        c.unpack_tar(evil, tmp_path / "e")
    assert not (tmp_path.parent / "outside.txt").exists()


def test_install_hip_end_to_end(server, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    blob = _tarball({"bin/amdhip64_7.dll": b"dll", "LICENSE": b"MIT"})
    _Handler.payload = blob
    d = c.Download("hip.tar.gz", f"{server}/hip.tar.gz", hashlib.sha256(blob).hexdigest(), len(blob), "MIT")
    dest = c.install_hip(d=d)
    assert (dest / "bin" / "amdhip64_7.dll").is_file() and (dest / ".openbroadcast-source").is_file()
    assert not (c.downloads_dir() / "hip.tar.gz").exists()          # the archive is not kept
    n = len(_Handler.requests)
    assert c.install_hip(d=d) == dest and len(_Handler.requests) == n   # already installed
    from openbroadcast.nvidia import runtime_env
    assert runtime_env.hip_dir({}) == dest


def test_report_finds_runtimes_where_nvidias_installers_put_them(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "amd")
    monkeypatch.setenv("OPENBROADCAST_COMPAT_DIR", str(tmp_path / "compat"))
    afx = tmp_path / "pf" / "NVIDIA Corporation" / "NVIDIA Audio Effects SDK"
    (afx / "models").mkdir(parents=True)
    (afx / "NVAudioEffects.dll").write_bytes(b"stand-in")         # a runtime: its library and models
    (tmp_path / "elsewhere" / "models").mkdir(parents=True)          # models alone are not a runtime
    monkeypatch.setenv("NV_VIDEO_EFFECTS_PATH", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("NVAFX_SDK_DIR", str(afx))
    from openbroadcast.setup import nvidia_runtimes
    monkeypatch.setattr(nvidia_runtimes, "_user_folders", lambda: [])
    for v in ("NV_AR_SDK_PATH", "HIP_PATH", "CUDA_PATH", "OPENBROADCAST_NVIDIA_AFX",
              "OPENBROADCAST_NVIDIA_VFX", "OPENBROADCAST_NVIDIA_AR"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(c, "gpus", lambda: [c.Gpu("AMD Radeon RX 9070 XT", "amd", "32.0.21013.1000")])
    r = c.report({})
    assert r.path == "amd" and r.runtimes["afx"] == str(afx) and r.runtimes["vfx"] is None
    assert any("HIP runtime" in p for p in r.problems)
    assert any("compatibility layer is missing" in p for p in r.problems)


# what earlier releases pinned: (kind, version, build) -> SHA-256 of the build's file list
EARLIER_BUILDS = {
    ("afx", "1.6.1.2", "Ampere"): "7fc95aae3db8283cb34da23061639fc8bfc0897993f7f4c86a4a6bfcd426d2f6",   # 1.1.5
    ("afx", "1.6.1.7", "Ampere"): "309b5b9ea4a1aa39d9510d0647f2f37ad38a657f5e9fb6845896ca165f45d67d",   # 1.1.5 (NGC)
    ("vfx", "0.7.6", "Ampere"): "e993ef5b1f172d107801682a0467edfc8ad18922cc1f6b2880a808096ca4f701",     # 1.1.5
    ("ar", "0.8.7", "Ampere"): "857f537d1dd8b04c2bf1cbd7e960549fda09c1471977f82f814a32760c03099f",      # 1.1.5
}


def test_a_runtime_an_earlier_release_set_up_still_checks_out_after_an_upgrade():
    """An upgrade keeps every NVIDIA build an earlier release pinned, with exactly the same files, so a
    runtime that release set up (from NVIDIA's packages, NGC or an installer) is still verified and
    used, and nothing has to be downloaded again."""
    import hashlib
    import json

    from openbroadcast.setup import nvidia_runtimes as nvrt
    now = {(k, b["version"], b["build"]): hashlib.sha256(json.dumps(b["files"], sort_keys=True).encode()).hexdigest()
           for k, builds in nvrt.manifest().items() for b in builds}
    for build, files in EARLIER_BUILDS.items():
        assert now.get(build) == files, build
