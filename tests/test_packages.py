"""Unpacking NVIDIA's Video Effects and AR packages without running them: a package built here in
NVIDIA's layout (non-solid NSIS: compressed header with the licence, one data block per file), the
maintainer script's record of it, and the setup's reading of it. No NVIDIA file is involved."""
from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import zlib
from pathlib import Path

import pytest

from openbroadcast.setup import nsis
from openbroadcast.setup import nvidia_runtimes as nvrt
from openbroadcast.setup.rtf import rtf_to_text

ROOT = Path(__file__).resolve().parents[1]

LICENCE_RTF = (rb"{\rtf1\ansi{\fonttbl{\f0 Arial;}}{\*\listtable{\list\listtemplateid1"
               rb"{\listlevel\levelnfc0\levelstartat1{\leveltext\'02\'00.;}{\levelnumbers\'01;}}"
               rb"{\listlevel\levelnfc0\levelstartat1{\leveltext\'03\'00.\'01;}{\levelnumbers\'01\'03;}}"
               rb"\listid7}}{\*\listoverridetable{\listoverride\listid7\listoverridecount0\ls1}}"
               rb"\pard\b NVIDIA SOFTWARE LICENSE AGREEMENT\par"
               rb"\pard\ls1\ilvl0 LICENSE\par\pard\ls1\ilvl1 Grant. You may \ldblquote use\rdblquote  it.\par"
               rb"\pard\ls1\ilvl1 Limits\'97 none\u8217?s here.\par\pard\ls1\ilvl0 RESTRICTIONS\par"
               rb"\pard\ls1\ilvl1 Only on NVIDIA Platforms.\par}")
FILES = {"NVVideoEffects.dll": b"MZ main library" * 50, "NVCVImage.dll": b"MZ image library",
         "models/SR_2x_con_86.engine.trtpkg": bytes(range(256)) * 400}
DOCS = {"ThirdPartyLicenses.txt": b"third-party notices", "NVIDIA Maxine EULA.pdf": b"%PDF-1.4 licence"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _deflate(b: bytes) -> bytes:
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(b) + c.flush()


def build_package(path: Path, blocks: list[tuple[bytes, bool]], header: bytes) -> None:
    """An NSIS package in NVIDIA's layout: stub, firstheader, compressed header, data blocks, CRC."""
    body = bytearray()
    h = _deflate(header)
    body += struct.pack("<I", len(h) | nsis.COMPRESSED) + h
    for data, compress in blocks:
        stored = _deflate(data) if compress else data
        body += struct.pack("<I", len(stored) | (nsis.COMPRESSED if compress else 0)) + stored
    total = 28 + len(body) + 4
    first = struct.pack("<II12sII", 0, 0xDEADBEEF, b"NullsoftInst", len(header), total)
    path.write_bytes(b"MZ" + bytes(510) + first + bytes(body) + b"CRC!")


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A Video Effects build, its package downloaded, and the plan the maintainer script records."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import nvidia_manifest
    header = b"\x00" * 300 + b"installer script and strings\x00" + LICENCE_RTF + b"\x00tail"
    blocks = [(b"uninstaller", True), (FILES["NVVideoEffects.dll"], True), (FILES["NVCVImage.dll"], False),
              (FILES["models/SR_2x_con_86.engine.trtpkg"], True), (DOCS["ThirdPartyLicenses.txt"], True),
              (DOCS["NVIDIA Maxine EULA.pdf"], False)]
    from openbroadcast.setup import components
    dl = components.downloads_dir()
    dl.mkdir(parents=True, exist_ok=True)
    pkg = dl / "vfx.exe"
    build_package(pkg, blocks, header)
    x = tmp_path / "vfx.exe.x"
    x.mkdir()
    for name, data in DOCS.items():
        (x / name).write_bytes(data)
    files = {n: [_sha(b), len(b)] for n, b in FILES.items()}
    plan = nvidia_manifest.package_plan(pkg, x, files)
    data = pkg.read_bytes()
    man = {"vfx": [{"version": "0.7.6", "build": "Ampere", "main": "NVVideoEffects.dll", "files": files,
                    "installer": {"name": "vfx.exe", "url": "http://127.0.0.1:9/vfx.exe", "size": len(data),
                                  "sha256": _sha(data)}, "package": plan}],
           "afx": [{"version": "1", "build": "Ampere", "main": "NVAudioEffects.dll", "installer": {}, "files": {}}],
           "ar": [{"version": "1", "build": "Ampere", "main": "nvARPose.dll", "installer": {}, "files": {}}]}
    monkeypatch.setattr(nvrt, "manifest", lambda: man)
    return pkg, man


def test_the_licence_is_read_from_the_package_with_its_numbering(package):
    text, lic = nvrt.licence("vfx")
    plan = nvrt.manifest()["vfx"][0]["package"]["licence"]
    assert plan["sha256"] == _sha(LICENCE_RTF)                    # the recorded text, checked when read
    assert lic == plan["id"]                                       # accepted by the agreement it is
    assert text.splitlines() == ["NVIDIA SOFTWARE LICENSE AGREEMENT", "1. LICENSE", "1.1 Grant. You may \u201cuse\u201d it.",
                                 "1.2 Limits\u2014 none\u2019s here.", "2. RESTRICTIONS", "2.1 Only on NVIDIA Platforms."]


def test_a_changed_licence_is_not_shown(package, monkeypatch):
    pkg, man = package
    man["vfx"][0]["package"]["licence"]["sha256"] = "0" * 64
    with pytest.raises(nsis.PackageError, match="licence"):
        nvrt.licence("vfx")


def test_the_runtime_is_unpacked_checked_and_the_package_deleted(package):
    pkg, _ = package
    v = nvrt.extract("vfx")
    dest = nvrt.private_dir("vfx")
    assert v.status == nvrt.VERIFIED and Path(v.path) == dest
    for name, data in {**FILES, **DOCS}.items():
        assert (dest / name).read_bytes() == data
    files = sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file())
    assert files == sorted([*FILES, *DOCS, ".openbroadcast-source"])            # nothing else from the package
    assert json.loads((dest / ".openbroadcast-source").read_text())["unpacked_from"] == "vfx.exe"
    assert not pkg.exists()                                                       # not kept once in place
    from openbroadcast.nvidia import resolved_trusted
    assert resolved_trusted(dest) == dest.resolve()                               # a protected folder


def test_a_block_that_is_not_the_recorded_one_is_refused_and_nothing_is_kept(package, monkeypatch):
    pkg, man = package
    blocks = man["vfx"][0]["package"]["blocks"]
    blocks["NVCVImage.dll"] = list(blocks["NVVideoEffects.dll"])                 # points at another file
    with pytest.raises(nsis.PackageError):
        nvrt.extract("vfx")
    assert not nvrt.private_dir("vfx").exists()
    assert not nvrt.private_dir("vfx").with_name("vfx.unpacking").exists()
    assert pkg.exists()                                                           # kept to try again


def _one_block(data: bytes, compress: bool) -> tuple[io.BytesIO, int]:
    stored = _deflate(data) if compress else data
    return io.BytesIO(b"pad!" + struct.pack("<I", len(stored) | (nsis.COMPRESSED if compress else 0)) + stored), len(stored)


@pytest.mark.parametrize("compress", [True, False])
def test_copy_block_checks_size_and_hash(compress):
    data = b"library bytes " * 1000
    f, stored = _one_block(data, compress)
    out = io.BytesIO()
    nsis.copy_block(f, 4, compress, stored, len(data), _sha(data), out)
    assert out.getvalue() == data
    with pytest.raises(nsis.PackageError):
        nsis.copy_block(f, 4, compress, stored, len(data), "0" * 64, io.BytesIO())       # other content
    with pytest.raises(nsis.PackageError):
        nsis.copy_block(f, 4, compress, stored + 1, len(data), _sha(data), io.BytesIO())  # other length word
    with pytest.raises(nsis.PackageError):
        nsis.copy_block(f, 4, not compress, stored, len(data), _sha(data), io.BytesIO())  # other flag


def test_copy_block_stops_at_the_recorded_size_without_inflating_the_rest():
    """A block that inflates to far more than recorded (a decompression bomb: 256 MB of zeros in a few
    hundred kB) is cut off at the recorded size: nothing past it is written, or even held in memory."""
    import tracemalloc
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    zero = bytes(1 << 20)
    stored_bytes = b"".join(c.compress(zero) for _ in range(256)) + c.flush()
    f = io.BytesIO(b"pad!" + struct.pack("<I", len(stored_bytes) | nsis.COMPRESSED) + stored_bytes)
    out = io.BytesIO()
    tracemalloc.start()
    try:
        with pytest.raises(nsis.PackageError, match="more than"):
            nsis.copy_block(f, 4, True, len(stored_bytes), 1000, _sha(bytes(1000)), out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(out.getvalue()) <= 1000
    assert peak < 16 << 20, f"{peak / 1e6:.0f} MB held while refusing a 256 MB bomb"


def test_a_truncated_package_is_refused():
    data = b"x" * 5000
    f, stored = _one_block(data, False)
    short = io.BytesIO(f.getvalue()[:-10])
    with pytest.raises(nsis.PackageError, match="ends"):
        nsis.copy_block(short, 4, False, stored, len(data), _sha(data), io.BytesIO())


@pytest.mark.parametrize("name", ["../evil.dll", "models/../../x", "/abs.dll", "C:/x.dll", "a\\b.dll", "", "models//x"])
def test_names_outside_the_runtime_folder_are_refused(tmp_path, name):
    with pytest.raises(nsis.PackageError):
        nvrt._inside(tmp_path, name)


def test_the_shipped_plans_cover_every_file_of_video_effects_and_ar():
    data = json.loads((ROOT / "openbroadcast" / "setup" / "nvidia_runtimes.json").read_text(encoding="utf-8"))
    for kind in ("vfx", "ar"):
        b = data["runtimes"][kind][0]
        plan = b["package"]
        assert set(plan["blocks"]) == set(b["files"])
        offsets = [o for o, _, _ in plan["blocks"].values()] + [d[2] for d in plan["docs"].values()]
        assert len(set(offsets)) == len(offsets) and all(o > plan["header"][0] for o in offsets)
        assert len(plan["licence"]["sha256"]) == 64 and plan["licence"]["end"] > plan["licence"]["start"]
        assert "June 5, 2024" in plan["licence"]["title"]
    assert "package" not in data["runtimes"]["afx"][0]           # Audio Effects: NVIDIA's installer only


def test_rtf_text_skips_tables_and_decodes_characters():
    rtf = rb"{\rtf1{\fonttbl{\f0 Times;}}{\colortbl;\red0\green0\blue0;}{\*\generator Word;}caf\'e9 \u8364? 5\tab x\par}"
    assert rtf_to_text(rtf) == "caf\u00e9 \u20ac 5\tx"
