"""Pin a NvidiaTranslator build into translator/.

OpenBroadcast consumes the translator as a build artifact: the self-contained Windows executable
that NvidiaTranslator's own CI (a private repository) built at a commit, from hash-locked build
inputs. This script, run by a maintainer with read access to that repository (through their own
`gh` login; no credential is stored here or in any build), fetches that artifact and records:

    translator/sasslift-win64.zip   the artifact, unchanged
    translator/PIN.json             commit, CI run, artifact SHA-256 and size, the build record
                                    inside the artifact, and the gate results for the commit

    python scripts/pin_translator.py --commit <sha> --gates <gates-run>/gates.json

The build comes from the CI run's workflow artifact, or, when the run stored none (artifacts
expire, and an account's artifact storage can be full), from the asset the same run attached to the
pre-release `build-<commit>` of that repository: the same files, zipped by the same job.

A revision is pinned only if its gate run (NvidiaTranslator's benchmarks/gates.py) passed on a clean
checkout of that commit, and the artifact's own build record names the same commit, unmodified. A
gate that asks for review (a changed corpus, say) needs `--reviewed "what was checked"`, which is
recorded with the pin.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "translator"
REPO = "thetrueartist/nvidiatranslator"
ARTIFACT = "sasslift-Windows"


def gh(*args: str, binary: bool = False):
    r = subprocess.run(["gh", "api", *args], capture_output=True, check=True)
    return r.stdout if binary else json.loads(r.stdout)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--commit", required=True, help="full commit SHA")
    ap.add_argument("--gates", required=True, type=Path)
    ap.add_argument("--reviewed", default="", help="what was checked for the gates that ask for review")
    a = ap.parse_args(argv)
    gates = json.loads(a.gates.read_text())
    if gates.get("result") == "fail" or gates.get("commit") != a.commit or gates.get("dirty"):
        sys.exit("the gate run must have passed on a clean checkout of this exact commit")
    if gates.get("result") == "review" and not a.reviewed.strip():
        sys.exit("the gate run asks for review: say what was checked with --reviewed")
    runs = gh(f"repos/{REPO}/actions/runs?head_sha={a.commit}&per_page=20")["workflow_runs"]
    run = next((r for r in runs if r["name"] == "CI" and r["conclusion"] == "success"), None)
    if run is None:
        sys.exit(f"no successful CI run of {REPO} at {a.commit}")
    arts = gh(f"repos/{REPO}/actions/runs/{run['id']}/artifacts")["artifacts"]
    art = next((x for x in arts if x["name"] == ARTIFACT and not x["expired"]), None)
    source = {"name": ARTIFACT, "ci_run": run["id"]}
    if art is not None:
        data = gh(f"repos/{REPO}/actions/artifacts/{art['id']}/zip", binary=True)
    else:
        tag = f"build-{a.commit[:12]}"
        try:
            release = gh(f"repos/{REPO}/releases/tags/{tag}")
        except subprocess.CalledProcessError:
            sys.exit(f"run {run['id']} has no {ARTIFACT} artifact (or it expired) and there is no release {tag}")
        art = next((x for x in release["assets"] if x["name"] == f"{ARTIFACT}.zip"), None)
        if art is None:
            sys.exit(f"release {tag} has no {ARTIFACT}.zip")
        if release.get("target_commitish") != a.commit:
            sys.exit(f"release {tag} is of {release.get('target_commitish')}, not {a.commit}")
        data = subprocess.run(["gh", "api", "-H", "Accept: application/octet-stream",
                               f"repos/{REPO}/releases/assets/{art['id']}"], capture_output=True, check=True).stdout
        source["release"] = tag
    digest = hashlib.sha256(data).hexdigest()
    if art.get("digest") and art["digest"] != f"sha256:{digest}":
        sys.exit(f"downloaded build {digest} does not match GitHub's digest {art['digest']}")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        build = json.loads(z.read("BUILD.json"))
        if "sasslift.exe" not in z.namelist():
            sys.exit("the artifact has no sasslift.exe")
    if build.get("commit") != a.commit or build.get("dirty"):
        sys.exit(f"the artifact was built from {build.get('commit')} (modified: {build.get('dirty')}), "
                 f"not {a.commit}")
    DEST.mkdir(exist_ok=True)
    (DEST / "sasslift-win64.zip").write_bytes(data)
    pin = {"repository": f"{REPO} (private)", "commit": a.commit,
           "pinned": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
           "artifact": {**source, "sha256": digest, "size": len(data)},
           "build": build,
           "gates": {"result": gates["result"], "baseline": gates.get("baseline"),
                     "summary": {g["name"]: g["status"] for g in gates.get("gates", [])},
                     **({"reviewed": a.reviewed.strip()} if gates.get("result") == "review" else {})}}
    (DEST / "PIN.json").write_text(json.dumps(pin, indent=1) + "\n", encoding="utf-8")
    print(f"pinned {a.commit[:12]}: {ARTIFACT} from CI run {run['id']}"
          f"{' (release ' + source['release'] + ')' if 'release' in source else ''}, {len(data)} bytes, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
