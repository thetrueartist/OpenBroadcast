"""OpenBroadcast's own packages of NVIDIA's public runtimes: make one, check one, pin it, and publish
it on OpenBroadcast's GitHub releases. Maintainer tool.

A package holds NVIDIA's unmodified runtime files, every one byte-identical to the file NVIDIA's
pinned installer installs and named as it installs it, with NVIDIA's licence documents, a NOTICE and
package.json (every file's SHA-256). The ZIP is reproducible: fixed order, times and attributes, the
libraries and documents deflated and the models (which do not compress) stored. The setup checks the
package against the SHA-256 pinned in openbroadcast/setup/nvidia_runtimes.json and every file in it
against NVIDIA's pinned build before it uses any of them (nvidia_runtimes.install_from_hosted).

    python scripts/runtime_package.py build afx --source DIR [--eula EULA.txt] [--out DIR] [--pin]
    python scripts/runtime_package.py verify afx ZIP
    python scripts/runtime_package.py pin afx ZIP
    python scripts/runtime_package.py published afx [--full]
    python scripts/runtime_package.py publish afx ZIP
    python scripts/runtime_package.py source afx         (NVIDIA's installer: name, link, SHA-256)

DIR is NVIDIA's pinned installer unpacked with 7-Zip (7z x -oDIR <installer>), or a folder NVIDIA's
installer installed (then pass NVIDIA's EULA.txt with --eula: the installer shows it but does not
install it). Every file is checked against the pinned hashes before anything is written.
`--pin` (or `pin`) records the package in nvidia_runtimes.json. `published` checks that the pinned package is on
the release (its size; --full downloads it and checks its SHA-256). `publish` creates the release
and uploads the package with the GitHub CLI: a maintainer's step, run by hand or by the Runtime
package workflow started with publish set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "openbroadcast" / "setup" / "nvidia_runtimes.json"
REPO = "thetrueartist/OpenBroadcast"

LICENCE_ID = "nvidia-sla-2024-06-05+ai-product-terms-2024-06-13"
LICENCE_TITLE = ("NVIDIA Software License Agreement (v. June 5, 2024) with the Product-Specific Terms for "
                 "NVIDIA AI Products (v. June 13, 2024)")

#: what each package holds: the pinned build, the installer its files come from, and NVIDIA's licence
#: documents in that installer (SHA-256, size; EULA.txt is the text the installer shows)
PACKAGES = {
    "afx": {
        "title": "NVIDIA Audio Effects",
        "version": "1.6.1.2", "build": "Ampere", "revision": 1,
        "installer": {"name": "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe",
                      "url": "https://international.download.nvidia.com/Windows/broadcast/sdk/AFX/"
                             "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe",
                      "size": 807453240,
                      "sha256": "731ec874965a5ffe8e1dd1336ffbee98f2d191f241ff63e219041ed9e4d76d7a"},
        "docs": {
            "EULA.txt": ["823340c6130572cbb0a64ae36d49ddf24768291e1a4a40788e8c04239d4d840a", 55034],
            "NVIDIA-Software-License-Agreement-2024.06.05.pdf":
                ["6b30455fc298a35988ec7ec245d124e744951c3506487ba5ad1ac1dd631eb34f", 535219],
            "Product-Specific-Terms-for-AI-Product-2024.06.13.pdf":
                ["f9aff0f542bcb0ce4ede8ed87dbeda11e59ce1b158728c41353efcdfa0d285ad", 429755],
            "ThirdPartyLicenses.txt": ["eab8cbd030b932e9c5bec5e5f2aec399b8d8eabe2bc4065ab320d0ca8d949afb", 98860],
        },
        "licence": "EULA.txt",
    },
}

#: every entry's time in the ZIP (NVIDIA's build date of the 1.6.1.2 installer)
STAMP = (2025, 1, 22, 0, 0, 0)
CHUNK = 1 << 20


class PackageProblem(Exception):
    pass


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def pinned_build(kind: str, man: dict | None = None) -> dict:
    spec = PACKAGES[kind]
    man = man or load_manifest()
    for b in man["runtimes"][kind]:
        if b["version"] == spec["version"] and b["build"] == spec["build"] and "files" in b:
            return b
    raise PackageProblem(f"{kind} {spec['version']} ({spec['build']}) is not in {MANIFEST.name}")


def names(kind: str) -> tuple[str, str, str]:
    """(release tag, package file name, download link)."""
    s = PACKAGES[kind]
    stem = f"{kind}-{s['version']}-{s['build'].lower()}-r{s['revision']}"
    tag, name = f"runtime-{stem}", f"openbroadcast-runtime-{stem}.zip"
    return tag, name, f"https://github.com/{REPO}/releases/download/{tag}/{name}"


# -- the package's own documents ---------------------------------------------------------------

def notice(kind: str) -> bytes:
    s, i = PACKAGES[kind], PACKAGES[kind]["installer"]
    text = f"""{s['title']} runtime {s['version']} ({s['build']}), packaged for OpenBroadcast
Package revision {s['revision']}

This package holds NVIDIA's {s['title']} runtime libraries and models, unmodified. Every file is
byte-identical to the file NVIDIA's public installer installs, under the same name:

  {i['name']}
  {i['url']}
  SHA-256 {i['sha256']}

package.json lists the SHA-256 and size of every file. OpenBroadcast's setup downloads this package,
checks it against its pinned SHA-256 and every file in it against NVIDIA's pinned build, shows
NVIDIA's licence (EULA.txt) and sets the runtime up only once the licence is accepted.

The NVIDIA files are NVIDIA Corporation's and are licensed by NVIDIA under the NVIDIA Software
License Agreement and the Product-Specific Terms for NVIDIA AI Products: EULA.txt (the text NVIDIA's
installer shows), NVIDIA-Software-License-Agreement-2024.06.05.pdf and
Product-Specific-Terms-for-AI-Product-2024.06.13.pdf. The third-party components NVIDIA's runtime
includes, and their licences, are listed in ThirdPartyLicenses.txt. OpenBroadcast's own licence does
not apply to any of these files.
"""
    return text.replace("\n", "\r\n").encode("utf-8")


def package_json(kind: str, build: dict) -> bytes:
    s = PACKAGES[kind]
    data = {
        "format": 1,
        "kind": kind,
        "title": s["title"],
        "version": s["version"],
        "build": s["build"],
        "revision": s["revision"],
        "source": s["installer"],
        "licence": {"file": s["licence"], "id": LICENCE_ID, "title": LICENCE_TITLE},
        "files": {n: build["files"][n] for n in sorted(build["files"])},
        "docs": {n: s["docs"][n] for n in sorted(s["docs"])},
    }
    return (json.dumps(data, indent=1) + "\n").encode("utf-8")


def plan(kind: str, build: dict) -> list[tuple[str, str, int]]:
    """(name, SHA-256, size) of every NVIDIA file in the package, in package order."""
    s = PACKAGES[kind]
    docs = [(n, *s["docs"][n]) for n in sorted(s["docs"])]
    return docs + [(n, *build["files"][n]) for n in sorted(build["files"])]


def member_names(kind: str, build: dict) -> list[str]:
    return ["NOTICE.txt", "package.json"] + [n for n, _, _ in plan(kind, build)]


# -- finding NVIDIA's files in a source folder ---------------------------------------------------

def locate(source: Path, eula: Path | None = None) -> dict[str, Path]:
    """Installed name -> file, for NVIDIA's unpacked installer (its own list of what it installs,
    nv/AudioFXSDK.nvi) or a folder it installed."""
    out: dict[str, Path] = {}
    nvi = source / "nv" / "AudioFXSDK.nvi"
    if nvi.is_file():
        for target, src in re.findall(r'<copyFile target="\$\{\{InstallLocation\}\}\\([^"]+)" source="([^"]+)"',
                                      nvi.read_text(encoding="utf-8")):
            out[target.replace("\\", "/")] = source / "nv" / src.replace("\\", "/")
    if (source / "EULA.txt").is_file():
        out.setdefault("EULA.txt", source / "EULA.txt")
    if eula is not None:
        out["EULA.txt"] = eula
    return out


def _source_file(source: Path, found: dict[str, Path], name: str) -> Path:
    p = found.get(name) or source.joinpath(*name.split("/"))
    if p.is_symlink() or not p.is_file():
        raise PackageProblem(f"{name} is not in {source}" + (" (a link is not used)" if p.is_symlink() else ""))
    return p


# -- making --------------------------------------------------------------------------------------

def _info(name: str, size: int, stored: bool) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(name, STAMP)
    zi.create_system = 3                                   # the same whatever system makes it
    zi.external_attr = 0o100644 << 16
    zi.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    zi.file_size = size
    return zi


def _stored(name: str) -> bool:
    return name.endswith(".trtpkg")                        # NVIDIA's models do not compress


def build(kind: str, source: Path, out_dir: Path, eula: Path | None = None) -> Path:
    """Check every file in source against the pins, then write the package to out_dir."""
    man_build = pinned_build(kind)
    found = locate(source, eula)
    items = plan(kind, man_build)
    paths = {}
    for name, sha, size in items:                          # everything is checked before writing
        p = _source_file(source, found, name)
        if p.stat().st_size != size or sha256(p) != sha:
            raise PackageProblem(f"{name} in {source} is not NVIDIA's pinned file")
        paths[name] = p
    out_dir.mkdir(parents=True, exist_ok=True)
    _, zname, _ = names(kind)
    out = out_dir / zname
    part = out.with_suffix(".zip.part")
    try:
        with zipfile.ZipFile(part, "w") as z:
            for name, data in (("NOTICE.txt", notice(kind)), ("package.json", package_json(kind, man_build))):
                with z.open(_info(name, len(data), False), "w") as w:
                    w.write(data)
            for name, sha, size in items:
                h, n = hashlib.sha256(), 0
                with open(paths[name], "rb") as f, z.open(_info(name, size, _stored(name)), "w") as w:
                    while chunk := f.read(CHUNK):
                        h.update(chunk)
                        n += len(chunk)
                        w.write(chunk)
                if n != size or h.hexdigest() != sha:
                    raise PackageProblem(f"{name} changed while it was packed")
        part.replace(out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return out


# -- checking ------------------------------------------------------------------------------------

def verify(kind: str, zpath: Path, man: dict | None = None) -> list[str]:
    """What is wrong with a package (empty when it is exactly what the setup expects)."""
    man = man or load_manifest()
    b = pinned_build(kind, man)
    problems = []
    pin = b.get("hosted")
    if pin:
        if zpath.stat().st_size != pin["size"] or sha256(zpath) != pin["sha256"]:
            problems.append(f"{zpath.name} is not the pinned package (size or SHA-256 differs)")
        if pin["name"] != zpath.name:
            problems.append(f"the pinned package is named {pin['name']}")
    with zipfile.ZipFile(zpath) as z:
        listed = [i.filename for i in z.infolist()]
        if listed != member_names(kind, b):
            problems.append("the package does not hold exactly the expected files in the expected order")
        own = {"NOTICE.txt": notice(kind), "package.json": package_json(kind, b)}
        for name, data in own.items():
            if name in listed and z.read(name) != data:
                problems.append(f"{name} differs from what this tool writes")
        for name, sha, size in plan(kind, b):
            if name not in listed:
                problems.append(f"{name} is missing")
                continue
            info = z.getinfo(name)
            if info.file_size != size:
                problems.append(f"{name} is not NVIDIA's pinned file")
                continue
            h = hashlib.sha256()
            with z.open(info) as f:
                while chunk := f.read(1 << 22):
                    h.update(chunk)
            if h.hexdigest() != sha:
                problems.append(f"{name} is not NVIDIA's pinned file")
    return problems


def pin(kind: str, zpath: Path) -> dict:
    """Record the package in nvidia_runtimes.json (on the build it holds)."""
    data = load_manifest()
    b = pinned_build(kind, data)
    s = PACKAGES[kind]
    tag, zname, url = names(kind)
    if zpath.name != zname:
        raise PackageProblem(f"expected {zname}")
    lic = s["licence"]
    b["hosted"] = {
        "name": zname, "tag": tag, "url": url, "revision": s["revision"],
        "size": zpath.stat().st_size, "sha256": sha256(zpath),
        "docs": {n: s["docs"][n] for n in sorted(s["docs"])},
        "licence": {"file": lic, "id": LICENCE_ID, "title": LICENCE_TITLE, "sha256": s["docs"][lic][0]},
    }
    problems = verify(kind, zpath, data)
    if problems:
        raise PackageProblem("; ".join(problems))
    MANIFEST.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return b["hosted"]


def published(kind: str, full: bool = False) -> str:
    """Raises PackageProblem unless the pinned package is on the release (its size; with full, its
    SHA-256 too). Returns what was checked."""
    pin_ = pinned_build(kind).get("hosted")
    if not pin_:
        raise PackageProblem(f"no package is pinned for {kind}")
    req = urllib.request.Request(pin_["url"], headers={"User-Agent": "openbroadcast-release-check",
                                                       **({} if full else {"Range": "bytes=0-0"})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            if not full:
                total = (r.headers.get("Content-Range") or "").rpartition("/")[2] if r.status == 206 \
                    else r.headers.get("Content-Length")
                if str(total) != str(pin_["size"]):
                    raise PackageProblem(f"{pin_['url']} is {total} bytes, not the pinned {pin_['size']}")
                return f"{pin_['name']}: on the release, {pin_['size']} bytes"
            h, n = hashlib.sha256(), 0
            while chunk := r.read(1 << 22):
                h.update(chunk)
                n += len(chunk)
                if n > pin_["size"]:
                    raise PackageProblem(f"{pin_['url']} is larger than the pinned package")
    except urllib.error.HTTPError as e:
        raise PackageProblem(f"{pin_['url']}: HTTP {e.code} (not published?)") from None
    if n != pin_["size"] or h.hexdigest() != pin_["sha256"]:
        raise PackageProblem(f"{pin_['url']} is not the pinned package")
    return f"{pin_['name']}: on the release, SHA-256 {pin_['sha256']}"


def release_notes(kind: str) -> str:
    s, i = PACKAGES[kind], PACKAGES[kind]["installer"]
    pin_ = pinned_build(kind)["hosted"]
    return f"""{s['title']} runtime {s['version']} ({s['build']} build), packaged for OpenBroadcast's setup.

OpenBroadcast's setup downloads this package by itself. There is nothing to do with it by hand.

Every library and model in it is NVIDIA's file, unmodified and byte-identical to what NVIDIA's public
installer installs ({i['name']}, SHA-256 `{i['sha256']}`). The setup checks the package against its
pinned SHA-256 and every file in it against NVIDIA's pinned build before it uses any of them.

NVIDIA's files are licensed by NVIDIA under the NVIDIA Software License Agreement and the
Product-Specific Terms for NVIDIA AI Products (EULA.txt in the package). Third-party components are
listed in ThirdPartyLicenses.txt. OpenBroadcast's licence does not cover them; see docs/licensing.md.

`{pin_['name']}`: {pin_['size']} bytes, SHA-256 `{pin_['sha256']}`
"""


def publish(kind: str, zpath: Path) -> None:
    """A maintainer's step: create the release (not marked latest) and upload the checked package."""
    problems = verify(kind, zpath)
    if problems or not pinned_build(kind).get("hosted"):
        raise PackageProblem("not published: " + ("; ".join(problems) or "the package is not pinned yet"))
    tag, zname, _ = names(kind)
    s = PACKAGES[kind]
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(release_notes(kind))
    try:
        subprocess.run(["gh", "release", "create", tag, str(zpath), "--repo", REPO, "--latest=false",
                        "--title", f"{s['title']} runtime {s['version']} ({s['build']}), package r{s['revision']}",
                        "--notes-file", f.name], check=True)
    finally:
        Path(f.name).unlink(missing_ok=True)
    print(published(kind))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("kind", choices=sorted(PACKAGES))
    b.add_argument("--source", required=True, type=Path)
    b.add_argument("--eula", type=Path)
    b.add_argument("--out", type=Path, default=ROOT / "build" / "runtime-packages")
    b.add_argument("--pin", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("kind", choices=sorted(PACKAGES))
    v.add_argument("zip", type=Path)
    n = sub.add_parser("pin")
    n.add_argument("kind", choices=sorted(PACKAGES))
    n.add_argument("zip", type=Path)
    p = sub.add_parser("published")
    p.add_argument("kind", choices=sorted(PACKAGES))
    p.add_argument("--full", action="store_true")
    o = sub.add_parser("source")
    o.add_argument("kind", choices=sorted(PACKAGES))
    u = sub.add_parser("publish")
    u.add_argument("kind", choices=sorted(PACKAGES))
    u.add_argument("zip", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            out = build(a.kind, a.source, a.out, a.eula)
            print(f"{out}: {out.stat().st_size} bytes, SHA-256 {sha256(out)}")
            if a.pin:
                pin(a.kind, out)
                print(f"pinned in {MANIFEST.relative_to(ROOT)}")
        elif a.cmd == "verify":
            problems = verify(a.kind, a.zip)
            for x in problems:
                print(f"problem: {x}")
            if problems:
                return 1
            print(f"{a.zip.name}: every file is NVIDIA's pinned file" +
                  (", and the package is the pinned one" if pinned_build(a.kind).get("hosted") else ""))
        elif a.cmd == "pin":
            h = pin(a.kind, a.zip)
            print(f"pinned {h['name']} ({h['size']} bytes, SHA-256 {h['sha256']}) in {MANIFEST.relative_to(ROOT)}")
        elif a.cmd == "published":
            print(published(a.kind, a.full))
        elif a.cmd == "publish":
            publish(a.kind, a.zip)
        elif a.cmd == "source":
            i = PACKAGES[a.kind]["installer"]
            print(i["name"], i["url"], i["sha256"])
    except PackageProblem as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
