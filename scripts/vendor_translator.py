"""Pin a revision of NvidiaTranslator into vendor/nvidiatranslator.

OpenBroadcast does not keep its own copy of the translator: it consumes a pinned revision of the
standalone NvidiaTranslator repository, copied here unmodified with a manifest of SHA-256 hashes
(tests/test_vendor.py checks that nothing was edited). A revision is pinned only if it passed the
translator's validation gates (`benchmarks/gates.py` in NvidiaTranslator), whose result file is
required:

    python scripts/vendor_translator.py --repo ../nvidiatranslator --commit <sha> \\
        --gates <gates-run>/gates.json

The copy is taken with `git archive` at the commit, so uncommitted changes in the checkout never
reach the pin.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "vendor" / "nvidiatranslator"
#: what is vendored: what building and testing the pinned revision needs (the package, its tests,
#: its packaging, its general-purpose ZLUDA patches, its licences). Its documentation stays in its
#: repository.
INCLUDE = ("src/", "tests/", "packaging/", "zluda/", "pyproject.toml", "LICENSE", "THIRD_PARTY_NOTICES.md")
MANIFEST = "SHA256SUMS"
PIN = "PIN.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def files_of(dest: Path) -> dict[str, str]:
    """Relative path -> SHA-256 for every vendored file (the manifest and pin excluded)."""
    out = {}
    for p in sorted(dest.rglob("*")):
        if p.is_file() and p.name not in (MANIFEST, PIN) and "__pycache__" not in p.parts:
            out[p.relative_to(dest).as_posix()] = sha256(p.read_bytes())
    return out


def read_manifest(dest: Path) -> dict[str, str]:
    out = {}
    for line in (dest / MANIFEST).read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split("  ", 1)
            out[name] = h
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, type=Path, help="a NvidiaTranslator checkout")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--gates", required=True, type=Path, help="gates.json of a run at this commit")
    a = ap.parse_args(argv)

    commit = subprocess.run(["git", "rev-parse", "--verify", f"{a.commit}^{{commit}}"], cwd=a.repo,
                            capture_output=True, text=True, check=True).stdout.strip()
    gates = json.loads(a.gates.read_text())
    if gates.get("result") == "fail":
        sys.exit(f"{a.gates}: the gates failed; a failing revision is not pinned")
    if gates.get("commit") != commit or gates.get("dirty"):
        sys.exit(f"{a.gates} is for {gates.get('commit')}{' with uncommitted changes' if gates.get('dirty') else ''}, "
                 f"not for {commit}: run the gates on a clean checkout of the commit being pinned")

    raw = subprocess.run(["git", "archive", "--format=tar", commit], cwd=a.repo,
                         capture_output=True, check=True).stdout
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        members = [m for m in t.getmembers() if m.isfile() and m.name.startswith(INCLUDE)]
        t.extractall(DEST, members=members, filter="data")
    hashes = files_of(DEST)
    (DEST / MANIFEST).write_text("".join(f"{h}  {n}\n" for n, h in hashes.items()), encoding="utf-8")
    pin = {
        "repository": "thetrueartist/NvidiaTranslator (private)",
        "commit": commit,
        "vendored": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "gates": {"result": gates.get("result"), "baseline": gates.get("baseline"),
                  "summary": {g["name"]: g["status"] for g in gates.get("gates", [])}},
        "files": len(hashes),
    }
    (DEST / PIN).write_text(json.dumps(pin, indent=1) + "\n", encoding="utf-8")
    print(f"pinned {commit[:12]}: {len(hashes)} files, gates {gates.get('result')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
