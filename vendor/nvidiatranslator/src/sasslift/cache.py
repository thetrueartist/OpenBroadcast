"""Persistent cache of translated modules.

A process that loads a CUDA module image hands it to the translator every time it starts; NVIDIA's
runtimes load the same few hundred images on every launch. The cache keeps each result on disk,
keyed by everything that can change it:

- the image's SHA-256,
- this package's version and a digest of its own source (any change to the translator, even
  without a version bump, gives new keys),
- the SHA-256 of the nvdisasm that disassembled it,
- the target architecture and the translation options (the kernel subset asked for),
- the cache format.

An entry is a JSON file named by its key. It is written to a temporary file in the same folder
and renamed into place, so concurrent processes never see half an entry, and it carries the
SHA-256 of its PTX, which is checked on every read: a damaged or edited entry is deleted and
counts as a miss. Only complete results are kept (translated or partial); refusals and failures
are recomputed, so a transient failure (a missing or slow nvdisasm) is never remembered.

The cache holds code derived from the images it was given, on the machine that translated them,
in a folder chosen by the caller (`--cache` or SASSLIFT_CACHE_DIR). Without one, nothing is kept.
It protects against damage, not against another program running as the same user, which could
equally change the application itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

FORMAT = 1
#: entries larger than this are not read back (a damaged size field cannot make us read gigabytes)
MAX_ENTRY_BYTES = 512 << 20
#: when the folder grows past this, the least recently used entries are removed
DEFAULT_MAX_BYTES = int(os.environ.get("SASSLIFT_CACHE_MAX_MB", "2048")) << 20

_digests: dict[str, str] = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_digest() -> str:
    """Digest of the translator's own code. A frozen build records it at build time
    (`_build.SOURCE_DIGEST`), since its sources are not files on disk there."""
    if "source" not in _digests:
        try:
            from ._build import SOURCE_DIGEST  # type: ignore[attr-defined]
            _digests["source"] = SOURCE_DIGEST
        except ImportError:
            _digests["source"] = compute_source_digest(Path(__file__).resolve().parent)
    return _digests["source"]


def compute_source_digest(package_dir: Path) -> str:
    """SHA-256 over the package's .py files, by relative path and content, in sorted order."""
    h = hashlib.sha256()
    for p in sorted(package_dir.rglob("*.py")):
        if "__pycache__" in p.parts or p.name == "_build.py":
            continue
        h.update(p.relative_to(package_dir).as_posix().encode() + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def tool_digest(path: Path, memo: Path | None = None) -> str:
    """SHA-256 of a tool, remembered per path, size and modification time: for this process, and
    in `memo` (a JSON file) across processes, since the driver hook starts one process per module
    and hashing nvdisasm costs about 40 ms each time."""
    st = path.stat()
    k = f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}"
    if k in _digests:
        return _digests[k]
    known: dict = {}
    if memo is not None:
        try:
            known = json.loads(memo.read_text(encoding="utf-8"))
            if not isinstance(known, dict):
                known = {}
        except (OSError, ValueError):
            known = {}
    h = known.get(k)
    if not (isinstance(h, str) and len(h) == 64):
        h = _sha256_file(path)
        if memo is not None:
            known = {kk: v for kk, v in known.items() if not kk.startswith(f"{Path(path).resolve()}|")}
            known[k] = h
            try:
                memo.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=memo.parent, prefix=".tmp-tools-")
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(known, f)
                os.replace(tmp, memo)
            except OSError:
                pass
    _digests[k] = h
    return h


def cache_key(image_sha256: str, nvdisasm: Path, arch: str, only: set[str] | None,
              memo: Path | None = None) -> str:
    from . import __version__
    parts = {
        "format": FORMAT,
        "sasslift": __version__,
        "source": source_digest(),
        "nvdisasm": tool_digest(nvdisasm, memo),
        "arch": arch,
        "only": sorted(only) if only is not None else None,
        "image": image_sha256,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class TranslationCache:
    def __init__(self, folder: Path, max_bytes: int = DEFAULT_MAX_BYTES):
        self.folder = Path(folder)
        self.max_bytes = max_bytes

    def key(self, image_sha256: str, nvdisasm: Path, arch: str, only: set[str] | None) -> str:
        return cache_key(image_sha256, nvdisasm, arch, only, self.folder / "tools.json")

    def _path(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache keys are SHA-256 hex digests")
        return self.folder / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        """The stored result for `key`, or None. A damaged entry is removed."""
        p = self._path(key)
        try:
            if p.stat().st_size > MAX_ENTRY_BYTES:
                raise ValueError("entry too large")
            e = json.loads(p.read_bytes())
            if not (isinstance(e, dict) and e.get("format") == FORMAT and e.get("key") == key
                    and isinstance(e.get("ptx"), str) and isinstance(e.get("report"), dict)
                    and hashlib.sha256(e["ptx"].encode()).hexdigest() == e.get("ptx_sha256")):
                raise ValueError("entry does not match its key or checksum")
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            try:
                p.unlink()
            except OSError:
                pass
            return None
        try:
            os.utime(p)                                  # recency, for pruning
        except OSError:
            pass
        return e

    def put(self, key: str, ptx: str, report: dict) -> None:
        """Store a result atomically. Failures to write are ignored: the cache is an optimisation."""
        p = self._path(key)
        entry = {"format": FORMAT, "key": key, "created": time.time(), "report": report,
                 "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(), "ptx": ptx}
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".tmp-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(entry, f, separators=(",", ":"))
                os.replace(tmp, p)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            return
        self.prune()

    def entries(self) -> list[Path]:
        return [q for q in self.folder.glob("??/*.json") if not q.name.startswith(".tmp-")]

    def prune(self) -> None:
        """Remove least recently used entries until the folder is within max_bytes, and stale
        temporary files left by interrupted writers."""
        now = time.time()
        for t in self.folder.glob("??/.tmp-*.json"):
            try:
                if now - t.stat().st_mtime > 3600:
                    t.unlink()
            except OSError:
                pass
        files = []
        for q in self.entries():
            try:
                st = q.stat()
                files.append((st.st_mtime, st.st_size, q))
            except OSError:
                pass
        total = sum(s for _, s, _ in files)
        for _, size, q in sorted(files):
            if total <= self.max_bytes:
                break
            try:
                q.unlink()
                total -= size
            except OSError:
                pass

    def clear(self) -> int:
        n = 0
        for q in self.entries():
            try:
                q.unlink()
                n += 1
            except OSError:
                pass
        return n
