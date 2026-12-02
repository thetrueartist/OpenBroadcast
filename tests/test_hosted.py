"""OpenBroadcast's own package of NVIDIA's Audio Effects runtime, end to end: made by
scripts/runtime_package.py from made-up "NVIDIA" files, pinned, served by a local server standing in
for GitHub's releases, then downloaded, checked and unpacked by the setup. No NVIDIA account, no key
and no NGC request anywhere on this route."""
from __future__ import annotations

import copy
import hashlib
import http.server
import importlib.util
import json
import threading
import urllib.request
import zipfile
from pathlib import Path

import pytest

from openbroadcast.setup import components, ngc
from openbroadcast.setup import nvidia_runtimes as nvrt
from openbroadcast.setup.nsis import PackageError

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("runtime_package", ROOT / "scripts" / "runtime_package.py")
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)

FILES = {"NVAudioEffects.dll": b"MZ audio effects" * 64, "cublas64_12.dll": b"MZ cublas" * 4000,
         "models/denoiser_48k.trtpkg": bytes(range(256)) * 512, "models/readme.txt": b"models\r\n"}
EULA = "NVIDIA SOFTWARE LICENSE AGREEMENT\r\n1. LICENSE\r\n".encode()
DOCS = {"EULA.txt": EULA, "ThirdPartyLicenses.txt": b"third-party notices"}
LICENCE_ID = rp.LICENCE_ID
RELEASE_URL = nvrt._release_url                       # the real link check (the fixture relaxes it)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _source(root: Path, files=FILES, docs=DOCS) -> Path:
    """A folder as NVIDIA's installer leaves it, with the licence it shows beside it."""
    for name, data in {**files, **docs}.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


class _Release(http.server.BaseHTTPRequestHandler):
    """GitHub's release downloads, as far as the setup sees them: a file, with ranges."""
    body = b""
    status = 200
    seen: list = []

    def do_GET(self):  # noqa: N802
        cls = type(self)
        cls.seen.append((self.path, self.headers.get("Range"), self.headers.get("Authorization")))
        if cls.status != 200:
            self.send_response(cls.status)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        end = int(rng.split("-")[1]) + 1 if rng and rng.split("-")[1] else len(cls.body)
        data = cls.body[start:end]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(data)))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(cls.body)}")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def _manifest(path: Path) -> None:
    files = {n: [_sha(b), len(b)] for n, b in FILES.items()}
    stub = {"version": "1", "build": "Ampere", "installer": {}, "files": {}}
    data = {"_note": "test", "runtimes": {
        "afx": [{"version": "1.6.1.2", "build": "Ampere", "main": "NVAudioEffects.dll", "installer": {},
                 "files": files}],
        "vfx": [{**stub, "main": "NVVideoEffects.dll"}], "ar": [{**stub, "main": "nvARPose.dll"}]}}
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


@pytest.fixture
def tool(monkeypatch, tmp_path):
    """The packaging tool, on a made-up manifest and made-up NVIDIA documents."""
    man = tmp_path / "nvidia_runtimes.json"
    _manifest(man)
    monkeypatch.setattr(rp, "MANIFEST", man)
    spec = copy.deepcopy(rp.PACKAGES["afx"])
    spec["docs"] = {n: [_sha(b), len(b)] for n, b in DOCS.items()}
    monkeypatch.setitem(rp.PACKAGES, "afx", spec)
    return tmp_path


@pytest.fixture
def release(tool, monkeypatch, tmp_path):
    """A package made and pinned by the tool, on a local stand-in for the release, and the setup
    reading that manifest."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    zpath = rp.build("afx", _source(tmp_path / "nvidia"), tmp_path / "out")
    rp.pin("afx", zpath)
    data = json.loads(rp.MANIFEST.read_text(encoding="utf-8"))["runtimes"]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Release)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Release.body, _Release.status, _Release.seen = zpath.read_bytes(), 200, []
    h = data["afx"][0]["hosted"]
    h["url"] = f"http://127.0.0.1:{srv.server_address[1]}/releases/download/{h['tag']}/{h['name']}"
    monkeypatch.setattr(nvrt, "manifest", lambda: data)
    monkeypatch.setattr(nvrt, "_release_url", lambda url: url)          # plain HTTP for the stand-in
    monkeypatch.setattr(ngc, "_api", lambda *a, **k: pytest.fail("NGC was contacted"))
    srv.zpath = zpath
    srv.man = data
    yield srv
    srv.shutdown()


def _installed() -> list[str]:
    dest = nvrt.private_dir("afx")
    return sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file())


# -- the setup -------------------------------------------------------------------------------------

def test_the_runtime_comes_from_our_release_with_no_account_and_every_file_checked(release):
    pkg = nvrt.fetch_hosted_package("afx")
    text, lic = nvrt.hosted_licence("afx")
    assert text == "NVIDIA SOFTWARE LICENSE AGREEMENT\n1. LICENSE\n" and lic == LICENCE_ID
    v = nvrt.install_from_hosted("afx")
    dest = nvrt.private_dir("afx")
    assert v.status == nvrt.VERIFIED and Path(v.path) == dest and v.version == "1.6.1.2"
    assert _installed() == sorted([".openbroadcast-source", *FILES, *DOCS])      # nothing else
    for name, data in FILES.items():
        assert (dest / name).read_bytes() == data
    source = json.loads((dest / ".openbroadcast-source").read_text())
    assert source["from"] == "OpenBroadcast release" and source["sha256"] == _sha(release.zpath.read_bytes())
    assert not pkg.exists()                                             # deleted once in place
    assert not dest.with_name("afx.unpacking").exists()
    assert all(auth is None for _, _, auth in _Release.seen)            # no account, no key, anywhere


def test_an_interrupted_download_resumes_where_it_stopped(release):
    part = nvrt.hosted_package_path("afx").with_suffix(".zip.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(_Release.body[:1000])
    assert nvrt.fetch_hosted_package("afx").read_bytes() == _Release.body
    assert [r for _, r, _ in _Release.seen] == ["bytes=1000-"]


def test_a_package_that_is_not_the_pinned_one_is_deleted_and_nothing_is_set_up(release):
    body = bytearray(_Release.body)
    body[len(body) // 2] ^= 1
    _Release.body = bytes(body)
    with pytest.raises(IOError, match="does not match"):
        nvrt.install_from_hosted("afx")
    path = nvrt.hosted_package_path("afx")
    assert not path.exists() and not path.with_suffix(".zip.part").exists()
    assert not nvrt.private_dir("afx").exists()


def test_a_download_larger_than_the_pinned_package_is_cut_off(release):
    _Release.body += b"\0" * 5000
    with pytest.raises(IOError, match="larger than the pinned"):
        nvrt.fetch_hosted_package("afx")
    path = nvrt.hosted_package_path("afx")
    assert not path.exists() and not path.with_suffix(".zip.part").exists()


def test_an_unpublished_package_or_an_unreachable_server_is_reported_as_unavailable(release):
    _Release.status = 404
    with pytest.raises(nvrt.HostedUnavailable) as e:
        nvrt.fetch_hosted_package("afx")
    assert e.value.status == 404 and "HTTP 404" in str(e.value)
    release.man["afx"][0]["hosted"]["url"] = "http://127.0.0.1:9/x.zip"          # nothing listens
    with pytest.raises(nvrt.HostedUnavailable) as e:
        nvrt.fetch_hosted_package("afx")
    assert e.value.status == 0


def test_only_an_https_link_is_used(release, monkeypatch):
    monkeypatch.setattr(nvrt, "_release_url", RELEASE_URL)
    h = release.man["afx"][0]["hosted"]
    with pytest.raises(nvrt.HostedUnavailable, match="not an HTTPS link"):
        nvrt.hosted_download("afx")
    h["url"] = "https://github.com/o/r/releases/download/t/p.zip"
    assert nvrt.hosted_download("afx").url == h["url"]


def test_a_redirect_from_https_to_plain_http_is_refused():
    handler = components._NoDowngrade()
    req = urllib.request.Request("https://github.com/o/r/releases/download/t/p.zip")
    with pytest.raises(urllib.error.HTTPError, match="refused"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://objects.example/p.zip")
    ok = handler.redirect_request(req, None, 302, "Found", {}, "https://objects.example/p.zip")
    assert ok.full_url == "https://objects.example/p.zip"


def test_a_file_in_the_package_that_is_not_nvidias_pinned_file_is_refused(release):
    nvrt.fetch_hosted_package("afx")
    release.man["afx"][0]["files"]["cublas64_12.dll"][0] = _sha(b"another library")
    with pytest.raises(PackageError, match="cublas64_12.dll"):
        nvrt.install_from_hosted("afx")
    assert not nvrt.private_dir("afx").exists() and not nvrt.private_dir("afx").with_name("afx.unpacking").exists()
    assert nvrt.hosted_package_path("afx").exists()                     # kept to try again


def test_a_file_missing_from_the_package_is_refused(release):
    release.man["afx"][0]["files"]["models/aec_48k.trtpkg"] = [_sha(b"m"), 1]
    with pytest.raises(PackageError, match="not in the package"):
        nvrt.install_from_hosted("afx")
    assert not nvrt.private_dir("afx").exists()


def test_a_licence_that_is_not_the_pinned_one_is_not_shown(release):
    nvrt.fetch_hosted_package("afx")
    release.man["afx"][0]["hosted"]["docs"]["EULA.txt"][0] = _sha(b"another licence")
    with pytest.raises(PackageError, match="licence"):
        nvrt.hosted_licence("afx")


def test_the_route_does_not_depend_on_the_gpu(release, monkeypatch):
    monkeypatch.setattr(nvrt.sys, "platform", "win32")
    assert nvrt.hosted_available("afx")              # nothing about the GPU is asked
    assert not nvrt.hosted_available("vfx")          # only what is pinned
    monkeypatch.setattr(nvrt.sys, "platform", "linux")
    assert not nvrt.hosted_available("afx")          # Windows libraries


# -- the packaging tool ---------------------------------------------------------------------------

def test_the_package_is_reproducible_and_holds_exactly_nvidias_files_and_their_licences(tool):
    src = _source(tool / "nvidia")
    a = rp.build("afx", src, tool / "a")
    b = rp.build("afx", src, tool / "b")
    assert a.name == "openbroadcast-runtime-afx-1.6.1.2-ampere-r1.zip"
    assert a.read_bytes() == b.read_bytes()
    with zipfile.ZipFile(a) as z:
        infos = z.infolist()
        assert [i.filename for i in infos] == ["NOTICE.txt", "package.json", "EULA.txt", "ThirdPartyLicenses.txt",
                                               "NVAudioEffects.dll", "cublas64_12.dll", "models/denoiser_48k.trtpkg",
                                               "models/readme.txt"]
        for i in infos:
            assert i.date_time == rp.STAMP and i.create_system == 3
            assert i.compress_type == (zipfile.ZIP_STORED if i.filename.endswith(".trtpkg") else zipfile.ZIP_DEFLATED)
        for name, data in {**FILES, **DOCS}.items():
            assert z.read(name) == data
        meta = json.loads(z.read("package.json"))
        assert meta["files"] == {n: [_sha(d), len(d)] for n, d in sorted(FILES.items())}
        assert meta["licence"]["id"] == LICENCE_ID and meta["source"] == rp.PACKAGES["afx"]["installer"]
        notice = z.read("NOTICE.txt").decode()
        assert "unmodified" in notice and rp.PACKAGES["afx"]["installer"]["sha256"] in notice
    assert rp.verify("afx", a) == []


@pytest.mark.parametrize("patched", [b"MZ cublaz" * 4000, b"MZ patched"])        # same size, other size
def test_a_source_file_that_is_not_nvidias_pinned_file_stops_the_build_before_anything_is_written(tool, patched):
    src = _source(tool / "nvidia", files={**FILES, "cublas64_12.dll": patched})
    with pytest.raises(rp.PackageProblem, match="cublas64_12.dll in .* is not NVIDIA's pinned file"):
        rp.build("afx", src, tool / "out")
    assert not (tool / "out").exists()


def test_the_package_is_the_same_whatever_system_makes_it(tool, monkeypatch):
    src = _source(tool / "nvidia")
    here = rp.build("afx", src, tool / "here").read_bytes()
    monkeypatch.setattr(rp.zipfile.sys, "platform", "win32")          # as when the owner builds on Windows
    assert rp.build("afx", src, tool / "windows").read_bytes() == here


def test_a_missing_licence_document_stops_the_build(tool):
    src = _source(tool / "nvidia", docs={"ThirdPartyLicenses.txt": DOCS["ThirdPartyLicenses.txt"]})
    with pytest.raises(rp.PackageProblem, match="EULA.txt"):
        rp.build("afx", src, tool / "out")
    rp.build("afx", src, tool / "out", eula=_source(tool / "eula", files={}, docs={"EULA.txt": EULA}) / "EULA.txt")


def test_a_linked_source_file_is_not_followed(tool):
    src = _source(tool / "nvidia")
    real = tool / "elsewhere.dll"
    real.write_bytes(FILES["cublas64_12.dll"])
    (src / "cublas64_12.dll").unlink()
    try:
        (src / "cublas64_12.dll").symlink_to(real)
    except OSError:
        pytest.skip("symbolic links are not available here")
    with pytest.raises(rp.PackageProblem, match="link"):
        rp.build("afx", src, tool / "out")


def test_nvidias_unpacked_installer_is_read_by_its_own_list_of_what_it_installs(tool):
    x = tool / "installer.x"
    places = {"NVAudioEffects.dll": "bin\\NVAudioEffects.dll", "cublas64_12.dll": "bin\\external\\cuda\\bin\\cublas64_12.dll",
              "models\\denoiser_48k.trtpkg": "bin\\models\\denoiser_48k.trtpkg", "models\\readme.txt": "bin\\models\\readme.txt",
              "ThirdPartyLicenses.txt": "bin\\external\\ThirdPartyLicenses.txt"}
    data = {**FILES, **DOCS}
    lines = []
    for target, source in places.items():
        p = x / "nv" / source.replace("\\", "/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data[target.replace("\\", "/")])
        lines.append(f'<copyFile target="${{{{InstallLocation}}}}\\{target}" source="{source}"/>')
    (x / "nv" / "AudioFXSDK.nvi").write_text("<nvi>\n" + "\n".join(lines) + "\n</nvi>\n", encoding="utf-8")
    (x / "EULA.txt").write_bytes(EULA)
    z = rp.build("afx", x, tool / "out")
    assert rp.verify("afx", z) == []
    assert z.read_bytes() == rp.build("afx", _source(tool / "installed"), tool / "out2").read_bytes()


def test_verify_finds_an_added_file_a_changed_notice_and_a_package_that_is_not_the_pinned_one(tool):
    z = rp.build("afx", _source(tool / "nvidia"), tool / "out")
    rp.pin("afx", z)
    assert rp.verify("afx", z) == []
    extra = tool / "extra" / z.name
    extra.parent.mkdir()
    extra.write_bytes(z.read_bytes())
    with zipfile.ZipFile(extra, "a") as zz:
        zz.writestr("setup.exe", b"MZ")
    problems = rp.verify("afx", extra)
    assert any("not the pinned package" in p for p in problems)
    assert any("exactly the expected files" in p for p in problems)
    changed = tool / "changed" / z.name
    changed.parent.mkdir()
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(changed, "w") as dst:
        for i in src.infolist():
            dst.writestr(i, src.read(i) if i.filename != "NOTICE.txt" else b"something else")
    assert any("NOTICE.txt differs" in p for p in rp.verify("afx", changed))


def test_the_release_check_compares_what_is_published_with_the_pin(tool, monkeypatch):
    z = rp.build("afx", _source(tool / "nvidia"), tool / "out")
    rp.pin("afx", z)
    data = json.loads(rp.MANIFEST.read_text())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Release)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        data["runtimes"]["afx"][0]["hosted"]["url"] = f"http://127.0.0.1:{srv.server_address[1]}/p.zip"
        rp.MANIFEST.write_text(json.dumps(data))
        _Release.body, _Release.status, _Release.seen = z.read_bytes(), 200, []
        assert "on the release" in rp.published("afx")
        assert _Release.seen[-1][1] == "bytes=0-0"                    # the size, without downloading it
        assert "SHA-256" in rp.published("afx", full=True)
        _Release.body = z.read_bytes()[:-1] + b"x"
        with pytest.raises(rp.PackageProblem, match="not the pinned package"):
            rp.published("afx", full=True)
        _Release.body = z.read_bytes() + b"x" * (5 << 20)
        with pytest.raises(rp.PackageProblem, match="larger than the pinned package"):
            rp.published("afx", full=True)
        _Release.body = z.read_bytes() + b"x"
        with pytest.raises(rp.PackageProblem, match="not the pinned"):
            rp.published("afx")
        _Release.status = 404
        with pytest.raises(rp.PackageProblem, match="HTTP 404"):
            rp.published("afx")
    finally:
        srv.shutdown()


def test_publishing_refuses_a_package_that_does_not_check_out(tool, monkeypatch):
    z = rp.build("afx", _source(tool / "nvidia"), tool / "out")
    monkeypatch.setattr(rp.subprocess, "run", lambda *a, **k: pytest.fail("published"))
    with pytest.raises(rp.PackageProblem, match="not pinned"):
        rp.publish("afx", z)
    rp.pin("afx", z)
    z.write_bytes(z.read_bytes() + b"x")
    with pytest.raises(rp.PackageProblem, match="not published"):
        rp.publish("afx", z)



# -- without the window (OpenBroadcastCLI --setup-runtime afx) --------------------------------------

@pytest.fixture
def cli(release, monkeypatch, tmp_path):
    from openbroadcast.core.state import StateStore
    from openbroadcast.setup import headless
    monkeypatch.setattr(nvrt, "hosted_available", lambda kind: True)
    monkeypatch.setattr(nvrt, "install", lambda *a, **k: pytest.fail("NVIDIA's installer was used"))

    def run(answer: str = "", state=None):
        import io
        out = io.StringIO()
        state = state or StateStore(tmp_path / "state.json", autosave=False)
        code = headless.setup_runtime("afx", state, io.StringIO(answer), out)
        return code, out.getvalue(), state
    run.codes = headless
    return run


def test_without_the_window_the_runtime_is_set_up_once_the_user_types_accept(cli):
    code, out, state = cli("accept\n")
    assert code == cli.codes.OK, out
    assert "NVIDIA SOFTWARE LICENSE AGREEMENT" in out and "Type accept" in out
    assert "administrator rights:" in out
    assert nvrt.verify("afx", nvrt.private_dir("afx")).usable
    assert LICENCE_ID in state.setting("nvidia_licences_accepted")
    # the app uses it from now on, as after the setup in the window
    from openbroadcast import nvidia
    assert state.setting("nvidia_afx_dir") == str(nvrt.private_dir("afx").resolve())
    assert nvidia.afx_runtime_dir(state.setting("nvidia_afx_dir")) == nvrt.private_dir("afx").resolve()
    assert all(auth is None for _, _, auth in _Release.seen)
    assert not nvrt.hosted_package_path("afx").exists()


@pytest.mark.parametrize("answer", ["", "\n", "yes\n", "no\n"])
def test_without_the_window_anything_but_accept_sets_nothing_up(cli, answer):
    code, out, state = cli(answer)
    assert code == cli.codes.DECLINED and "nothing was set up" in out
    assert not nvrt.private_dir("afx").exists()
    assert not state.setting("nvidia_licences_accepted")


def test_without_the_window_a_licence_accepted_before_is_not_asked_again(cli):
    code, out, state = cli("accept\n")
    assert code == cli.codes.OK
    import shutil
    shutil.rmtree(nvrt.private_dir("afx"))
    code, out, _ = cli("", state)                                       # nothing typed this time
    assert code == cli.codes.OK and "Type accept" not in out and "accepted on" in out


def test_without_the_window_a_runtime_already_set_up_is_not_downloaded_again(cli):
    assert cli("accept\n")[0] == cli.codes.OK
    _Release.seen.clear()
    code, out, _ = cli("")
    assert code == cli.codes.OK and "already set up" in out and _Release.seen == []


def test_without_the_window_an_unavailable_package_is_reported_and_nothing_else_is_tried(cli):
    _Release.status = 404
    code, out, state = cli("accept\n")
    assert code == cli.codes.UNAVAILABLE and "HTTP 404" in out and "Nothing was set up" in out
    assert not nvrt.private_dir("afx").exists() and not state.setting("nvidia_licences_accepted")


def test_without_the_window_there_is_no_package_off_windows(monkeypatch):
    import io
    from openbroadcast.setup import headless
    monkeypatch.setattr(nvrt.sys, "platform", "linux")
    out = io.StringIO()
    assert headless.setup_runtime("afx", None, io.StringIO(), out) == headless.UNAVAILABLE
    assert "for Windows" in out.getvalue()


def test_the_command_line_runs_the_setup_without_the_window(monkeypatch):
    from openbroadcast import __main__ as entry
    from openbroadcast.setup import headless
    seen = []
    monkeypatch.setattr(headless, "setup_runtime", lambda kind: seen.append(kind) or 0)
    assert entry.main(["--setup-runtime", "afx"]) == 0 and seen == ["afx"]
    with pytest.raises(SystemExit):
        entry.main(["--setup-runtime", "vfx"])

# -- what ships ------------------------------------------------------------------------------------

def test_the_shipped_pin_is_the_packaging_tools_package_of_nvidias_pinned_build():
    """The pin the app ships names the package this tool makes from NVIDIA's pinned 1.6.1.2 build:
    its documents, its licence (the agreement the Video Effects and AR packages carry, so it is
    accepted once), an HTTPS link on OpenBroadcast's releases, and no file outside the build."""
    man = json.loads(nvrt.MANIFEST_PATH.read_text(encoding="utf-8"))["runtimes"]
    build = rp.pinned_build("afx", {"runtimes": man})
    h = build["hosted"]
    spec = rp.PACKAGES["afx"]
    tag, name, url = rp.names("afx")
    assert (h["tag"], h["name"], h["url"]) == (tag, name, url) and url.startswith("https://github.com/")
    assert h["docs"] == spec["docs"] and h["licence"]["sha256"] == spec["docs"]["EULA.txt"][0]
    assert h["licence"]["id"] == man["vfx"][0]["package"]["licence"]["id"] == man["ar"][0]["package"]["licence"]["id"]
    assert len(h["sha256"]) == 64 and 0 < h["size"] < 2 << 30                  # under GitHub's asset limit
    assert build["installer"]["sha256"] == spec["installer"]["sha256"]
    assert len(build["files"]) == 18 and set(h["docs"]) <= set(nvrt.LICENCE_FILES)
    assert sum(1 for b in man["afx"] if "hosted" in b) == 1
