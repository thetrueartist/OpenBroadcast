"""NVIDIA's NGC catalog, with the user's own NGC API key: how the setup gets NVIDIA's Audio Effects
runtime on a computer without an NVIDIA GPU (NVIDIA distributes it there as a ZIP and model files,
with no installer and no GPU check).

The key goes only to api.ngc.nvidia.com, over HTTPS, as NVIDIA's own download script sends it (a
personal key is the bearer token). NGC answers a file request with a redirect to a short-lived
signed link on NVIDIA's file servers; that link is fetched without the key. The key is never
written to disk or to a log by this module.

Every file is checked against the SHA-256 pinned in nvidia_runtimes.json, whatever NGC says, and a
file that does not match is deleted.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

API_HOST = "api.ngc.nvidia.com"
API = f"https://{API_HOST}"
UA = {"User-Agent": "openbroadcast-setup"}
Progress = Callable[[str, int, int], None]


class NgcError(IOError):
    """status: the HTTP status NGC answered with (0 for other failures)."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def explain(status: int) -> str:
    return {401: "NGC did not accept the API key (check it, or generate a new one)",
            403: "this NGC account may not download it",
            402: "this NGC account is not entitled to it (NVIDIA lists it for the NVIDIA Developer Program "
                 "or NVIDIA AI Enterprise)",
            404: "NGC does not have it (any more)"}.get(status, f"NGC answered HTTP {status}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _api(path: str, key: str):
    """A request to NGC's API with the key; redirects are returned, not followed (so the key never
    goes to another host)."""
    if not path.startswith("/v2/"):
        raise NgcError(f"not an NGC API path: {path}")
    req = urllib.request.Request(API + path, headers={**UA, "Accept": "application/json",
                                                       "Authorization": f"Bearer {key}"})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        return opener.open(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return e
        raise NgcError(explain(e.code), e.code) from None
    except OSError as e:
        raise NgcError(f"NGC could not be reached: {e}") from None


def _signed(url: str) -> str:
    u = urllib.parse.urlparse(url)
    if u.scheme != "https" or not u.hostname:
        raise NgcError("NGC redirected to a link that is not HTTPS")
    return url


def check_key(key: str, resource: str) -> None:
    """Raises NgcError if NGC does not accept the key for this resource (a quick metadata request)."""
    path = resource.split("/versions/")[0]
    with _api(path, key) as r:
        r.read(1 << 16)


def model_files(path: str, key: str) -> dict[str, tuple[str, str]]:
    """{file name: (signed link, SHA-256 hex)} of an NGC model version."""
    with _api(path, key) as r:
        data = json.loads(r.read(4 << 20))
    out = {}
    for url, name, b64 in zip(data.get("urls", []), data.get("filepath", []), data.get("sha256_base64", [])):
        out[name] = (_signed(url), base64.b64decode(b64).hex())
    return out


def fetch(url: str, dest: Path, size: int, sha256: str, label: str, progress: Optional[Progress] = None,
          cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Download a signed link (no key) to dest, checking size and SHA-256 against the pinned values."""
    from .components import Cancelled
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == size and _sha256(dest, cancelled) == sha256:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    h, n = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(urllib.request.Request(_signed(url), headers=UA), timeout=120) as r, \
                open(part, "wb") as out:
            while chunk := r.read(1 << 20):
                if cancelled():
                    raise Cancelled()
                n += len(chunk)
                if n > size:
                    raise NgcError(f"{dest.name} is larger than the pinned {size} bytes")
                h.update(chunk)
                out.write(chunk)
                if progress:
                    progress(label, n, size)
    except NgcError:
        part.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as e:
        part.unlink(missing_ok=True)
        raise NgcError(f"{dest.name}: download failed (HTTP {e.code})", e.code) from None
    except OSError as e:
        part.unlink(missing_ok=True)
        raise NgcError(f"{dest.name}: download failed: {e}") from None
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    if n != size or h.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise NgcError(f"{dest.name} is not the pinned file (SHA-256 {h.hexdigest()})")
    os.replace(part, dest)
    return dest


def fetch_file(path: str, key: str, dest: Path, size: int, sha256: str, label: str,
               progress: Optional[Progress] = None, cancelled: Callable[[], bool] = lambda: False) -> Path:
    """An NGC resource file: ask NGC (with the key) where it is, fetch it from there (without)."""
    if dest.is_file() and dest.stat().st_size == size and _sha256(dest, cancelled) == sha256:
        return dest
    r = _api(path, key)
    with r:
        loc = r.headers.get("Location") if getattr(r, "code", 200) in (301, 302, 303, 307, 308) else None
    if not loc:
        raise NgcError(f"NGC did not give a download link for {dest.name}")
    return fetch(loc, dest, size, sha256, label, progress, cancelled)


def _sha256(p: Path, cancelled: Callable[[], bool]) -> str:
    from .components import Cancelled
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            if cancelled():
                raise Cancelled()
            h.update(chunk)
    return h.hexdigest()
