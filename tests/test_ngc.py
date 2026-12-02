"""Getting NVIDIA's Audio Effects runtime from NGC with the user's key: a local server stands in for
NGC's API (which wants the key) and NVIDIA's file servers (signed links, which must not get it)."""
from __future__ import annotations

import base64
import hashlib
import http.server
import io
import json
import threading
import zipfile
from pathlib import Path

import pytest

from openbroadcast.setup import ngc
from openbroadcast.setup import nvidia_runtimes as nvrt

KEY = "nvapi-test-key"
RES = "/v2/org/nvidia/team/maxine/resources/maxine_windows_audio_effects_sdk"
PKG = "afx.zip"
MODEL_PATH = "/v2/org/nvidia/team/maxine/models/afx_win_denoiser/1.6.1-48k-ampere/files"
LIBS = {"NVAudioEffects.dll": b"MZ audio effects", "nvinfer_10.dll": b"MZ tensorrt" * 100}
MODEL = b"encrypted model" * 1000
PDF = b"%PDF-1.5 NVIDIA SOFTWARE LICENSE AGREEMENT"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _package() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bin/NVAudioEffects.dll", LIBS["NVAudioEffects.dll"])
        z.writestr("bin/external/nvtrt/bin/nvinfer_10.dll", LIBS["nvinfer_10.dll"])
        z.writestr("NVAIE_license.pdf", PDF)
        z.writestr("samples/effects_demo/effects_demo.exe", b"MZ not wanted")
    return buf.getvalue()


class _Ngc(http.server.BaseHTTPRequestHandler):
    files: dict = {}
    listing_sha: dict = {}
    seen: list = []
    entitled = True

    def do_GET(self):  # noqa: N802
        auth = self.headers.get("Authorization")
        type(self).seen.append((self.path.split("?")[0], auth))
        port = self.server.server_address[1]
        if self.path.startswith("/v2/"):
            if auth != f"Bearer {KEY}":
                return self._send(401, b'{"requestStatus":{"statusCode":"UNAUTHORIZED"}}')
            if not type(self).entitled:
                return self._send(402, b'{"requestStatus":{"statusCode":"PAYMENT_REQUIRED"}}')
            if self.path.startswith(RES + "/versions/"):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{port}/signed/{PKG}?sig=abc")
                self.end_headers()
                return
            if self.path == MODEL_PATH:
                names = ["denoiser_48k.trtpkg", "denoiser_48k.trtpkg.md5"]
                body = {"urls": [f"http://127.0.0.1:{port}/signed/{n}?sig=x" for n in names], "filepath": names,
                        "sha256_base64": [base64.b64encode(bytes.fromhex(type(self).listing_sha.get(n, _sha(b"md5"))))
                                          .decode() for n in names]}
                return self._send(200, json.dumps(body).encode())
            return self._send(200, b'{"recipe":{}}')
        if self.path.startswith("/signed/"):
            name = self.path.split("/signed/")[1].split("?")[0]
            return self._send(200, type(self).files[name])
        self._send(404, b"")

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    pkg = _package()
    _Ngc.files = {PKG: pkg, "denoiser_48k.trtpkg": MODEL, "denoiser_48k.trtpkg.md5": b"md5"}
    _Ngc.listing_sha = {"denoiser_48k.trtpkg": _sha(MODEL)}
    _Ngc.seen = []
    _Ngc.entitled = True
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Ngc)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(ngc, "API", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setattr(ngc, "_signed", lambda url: url)          # plain HTTP for the local stand-in
    files = {**{n: [_sha(b), len(b)] for n, b in LIBS.items()}, "models/denoiser_48k.trtpkg": [_sha(MODEL), len(MODEL)]}
    man = {"afx": [{"version": "1.6.1.7", "build": "Ampere", "main": "NVAudioEffects.dll", "files": files,
                    "ngc": {"package": {"name": PKG, "path": f"{RES}/versions/1.6.1/files/{PKG}", "size": len(pkg),
                                        "sha256": _sha(pkg)},
                            "members": {"NVAudioEffects.dll": "bin/NVAudioEffects.dll",
                                        "nvinfer_10.dll": "bin/external/nvtrt/bin/nvinfer_10.dll"},
                            "docs": {"NVAIE_license.pdf": [_sha(PDF), len(PDF), "NVAIE_license.pdf"]},
                            "models": {"models/denoiser_48k.trtpkg": MODEL_PATH},
                            "licence": {"id": "nvidia-sla", "file": "NVAIE_license.pdf", "sha256": _sha(PDF)}}}],
           "vfx": [{"version": "1", "build": "Ampere", "main": "NVVideoEffects.dll", "installer": {}, "files": {}}],
           "ar": [{"version": "1", "build": "Ampere", "main": "nvARPose.dll", "installer": {}, "files": {}}]}
    monkeypatch.setattr(nvrt, "manifest", lambda: man)
    yield srv
    srv.shutdown()


def test_the_runtime_comes_from_ngc_checked_and_the_key_only_goes_to_the_api(server):
    pkg = nvrt.fetch_ngc_package("afx", KEY)
    pdf, lic = nvrt.ngc_licence("afx")
    assert pdf == PDF and lic == "nvidia-sla"
    v = nvrt.install_from_ngc("afx", KEY)
    dest = nvrt.private_dir("afx")
    assert v.status == nvrt.VERIFIED and Path(v.path) == dest
    files = sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file())
    assert files == [".openbroadcast-source", "NVAIE_license.pdf", "NVAudioEffects.dll", "models/denoiser_48k.trtpkg",
                     "nvinfer_10.dll"]                                  # nothing else from the package
    assert not pkg.exists()                                             # deleted once in place
    for path, auth in _Ngc.seen:
        assert (auth == f"Bearer {KEY}") == path.startswith("/v2/"), (path, auth)   # the key: API only


def test_a_key_ngc_refuses_and_an_account_without_entitlement_are_explained(server):
    with pytest.raises(ngc.NgcError) as e:
        nvrt.fetch_ngc_package("afx", "nvapi-wrong")
    assert e.value.status == 401 and "did not accept the API key" in str(e.value)
    _Ngc.entitled = False
    with pytest.raises(ngc.NgcError) as e:
        nvrt.fetch_ngc_package("afx", KEY)
    assert e.value.status == 402 and "not entitled" in str(e.value)


def test_a_model_ngc_lists_differently_from_the_pin_is_refused(server):
    _Ngc.listing_sha["denoiser_48k.trtpkg"] = _sha(b"another model")
    with pytest.raises(ngc.NgcError, match="different"):
        nvrt.install_from_ngc("afx", KEY)
    assert not nvrt.private_dir("afx").exists()
    assert not nvrt.private_dir("afx").with_name("afx.unpacking").exists()
    assert nvrt.ngc_package_path("afx").exists()                         # kept to try again


def test_a_download_is_cut_off_at_its_pinned_size_and_a_wrong_one_deleted(server, tmp_path):
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/signed/denoiser_48k.trtpkg"
    dest = tmp_path / "m.bin"
    with pytest.raises(ngc.NgcError, match="larger"):
        ngc.fetch(url, dest, 100, _sha(MODEL[:100]), "x")
    assert not dest.exists() and not dest.with_suffix(".bin.part").exists()
    with pytest.raises(ngc.NgcError, match="not the pinned file"):
        ngc.fetch(url, dest, len(MODEL), _sha(b"other"), "x")
    assert not dest.exists() and not dest.with_suffix(".bin.part").exists()
    assert ngc.fetch(url, dest, len(MODEL), _sha(MODEL), "x").read_bytes() == MODEL


def test_a_package_member_must_be_exactly_the_pinned_file(server, monkeypatch):
    nvrt.fetch_ngc_package("afx", KEY)
    files = nvrt.manifest()["afx"][0]["files"]
    files["nvinfer_10.dll"] = [_sha(b"other"), len(LIBS["nvinfer_10.dll"])]
    from openbroadcast.setup.nsis import PackageError
    with pytest.raises(PackageError):
        nvrt.install_from_ngc("afx", KEY)
    assert not nvrt.private_dir("afx").exists()


def test_a_licence_that_is_not_the_pinned_one_is_not_shown(server):
    nvrt.fetch_ngc_package("afx", KEY)
    docs = nvrt.manifest()["afx"][0]["ngc"]["docs"]
    docs["NVAIE_license.pdf"][0] = _sha(b"another licence")
    from openbroadcast.setup.nsis import PackageError
    with pytest.raises(PackageError, match="licence"):
        nvrt.ngc_licence("afx")
