"""Live: OpenBroadcast's published package of NVIDIA's Audio Effects runtime, from the real public
release. It downloads the 1.09 GB package, so it runs only when asked (OPENBROADCAST_LIVE_RELEASE=1;
the Runtime package workflow runs it once the package is published, on Windows and Linux).

What it shows: an interrupted download resumes with a range request; the package and every NVIDIA
file in it match their pins; NVIDIA's licence is the agreement the Video Effects and AR packages
carry; and the whole route sends no credential, reaches only GitHub, never NGC or NVIDIA, starts no
process (no installer, no elevation) and writes only into the user's own folder. With
OPENBROADCAST_EXPECT_STANDARD_USER=1 it also checks that it ran without administrator rights."""
from __future__ import annotations

import hashlib
import http.client
import os
import subprocess

import pytest

from openbroadcast.setup import components, headless, ngc
from openbroadcast.setup import nvidia_runtimes as nvrt

pytestmark = pytest.mark.skipif(os.environ.get("OPENBROADCAST_LIVE_RELEASE") != "1",
                                reason="downloads the published 1.09 GB package: set OPENBROADCAST_LIVE_RELEASE=1")

GITHUB = {"github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


@pytest.fixture
def wire(monkeypatch, tmp_path):
    """Every HTTP request the setup sends, as it goes on the wire (host, path and headers, redirects
    included), with NGC, NVIDIA's installer and any new process ruled out."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    sent: list[dict] = []
    put, header = http.client.HTTPConnection.putrequest, http.client.HTTPConnection.putheader

    def putrequest(self, method, url, *a, **k):
        sent.append({"method": method, "host": getattr(self, "_tunnel_host", None) or self.host,
                     "url": url, "headers": {}})
        return put(self, method, url, *a, **k)

    def putheader(self, name, *values):
        sent[-1]["headers"][str(name).lower()] = ", ".join(
            v.decode("latin-1") if isinstance(v, bytes) else str(v) for v in values)
        return header(self, name, *values)

    monkeypatch.setattr(http.client.HTTPConnection, "putrequest", putrequest)
    monkeypatch.setattr(http.client.HTTPConnection, "putheader", putheader)
    monkeypatch.setattr(ngc, "_api", lambda *a, **k: pytest.fail("NGC was contacted"))
    monkeypatch.setattr(nvrt, "install", lambda *a, **k: pytest.fail("NVIDIA's installer was used"))
    monkeypatch.setattr(nvrt, "run_installer", lambda *a, **k: pytest.fail("an installer was started"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail(f"a process was started: {a}"))
    return sent


def test_the_published_package_sets_up_audio_effects_with_no_account_key_or_elevation(wire, tmp_path):
    build = nvrt.hosted_build("afx")
    h = build["hosted"]
    assert h["url"].startswith("https://github.com/thetrueartist/OpenBroadcast/releases/download/")

    # 1. a download stopped a quarter of the way through ...
    seen = [0]
    with pytest.raises(components.Cancelled):
        nvrt.fetch_hosted_package("afx", lambda what, n, total: seen.__setitem__(0, n),
                                  lambda: seen[0] >= h["size"] // 4)
    part = nvrt.hosted_package_path("afx").with_suffix(".zip.part")
    have = part.stat().st_size
    assert 0 < have < h["size"]

    # 2. ... resumes where it stopped, and the whole package is the pinned one
    pkg = nvrt.fetch_hosted_package("afx")
    assert f"bytes={have}-" in [r["headers"].get("range") for r in wire]
    assert pkg.stat().st_size == h["size"] and _sha(pkg) == h["sha256"]

    # 3. NVIDIA's licence, from the package, is the agreement the Video Effects and AR packages carry
    text, lic = nvrt.hosted_licence("afx")
    assert "NVIDIA" in text and lic == h["licence"]["id"]
    assert lic == nvrt.manifest()["vfx"][0]["package"]["licence"]["id"]

    # 4. every file unpacked into the user's folder is NVIDIA's pinned file; the package is deleted
    v = nvrt.install_from_hosted("afx")
    dest = nvrt.private_dir("afx")
    assert v.status == nvrt.VERIFIED and v.version == "1.6.1.2", v
    assert dest.is_relative_to(tmp_path / "home")
    for name, (sha, size) in build["files"].items():
        f = dest / name
        assert f.stat().st_size == size and _sha(f) == sha, name
    for name, (sha, size) in h["docs"].items():
        if name in nvrt.LICENCE_FILES:
            assert _sha(dest / name) == sha, name
    assert not pkg.exists() and not part.exists() and not dest.with_name("afx.unpacking").exists()

    # 5. on the wire: GitHub only, no credential of any kind, nothing of NGC's or NVIDIA's
    assert wire and {r["host"] for r in wire} <= GITHUB, {r["host"] for r in wire}
    for r in wire:
        assert not {"authorization", "cookie", "proxy-authorization"} & set(r["headers"]), r
        assert "ngc" not in r["url"] and "nvidia" not in r["host"], r

    if os.environ.get("OPENBROADCAST_EXPECT_STANDARD_USER") == "1":
        assert headless.administrator() is False
