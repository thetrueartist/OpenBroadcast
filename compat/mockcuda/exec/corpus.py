"""The translator's kernel corpus through the executing mock driver, against its expected outputs.

    corpus.py <out dir> [--corpus <unpacked corpus.zip>] [--only name,name] [--variants lifted,rewritten,gshared] [--jobs N]

The same kernels, inputs, expected outputs and comparison as `sasslift.hw_validate` uses on a GPU;
here the "GPU" is ZLUDA's LLVM IR compiled for the CPU. A kernel that passes shows the translator's
PTX, ZLUDA's front end and GPU library, and this simulator agree with the expected output.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
from common import WINE  # noqa: E402

PACKAGE = common.sasslift_dir()
from sasslift import validate as validate_mod  # noqa: E402
from sasslift.hw_validate import planned_runs  # noqa: E402


def run_one(out: Path, corpus: Path, entry: dict, label: str) -> dict:
    name, _, variant = label.partition("@")
    kdir = corpus / name
    d = out / label.replace("@", "_")
    if d.exists():
        shutil.rmtree(d)
    (d / "dump").mkdir(parents=True)
    ptx = kdir / ("rewritten.ptx" if variant == "rewritten" else "lifted.ptx")
    shutil.copy2(ptx, d / "module.ptx")
    for f in ("nvcuda.dll", "krun.exe"):
        shutil.copy2(out / f, d / f)
    data = np.load(kdir / "data.npz")
    buffers = {k[3:]: data[k] for k in data.files if k.startswith("in_")}
    expected = {k[len("expected_"):]: data[k] for k in data.files if k.startswith("expected_")}
    scalars = {s["name"]: np.array(s["value"] if isinstance(s["value"], list) else [s["value"]], dtype=np.dtype(s["dtype"]))
               for s in entry["scalars"]}
    spec = ["module module.ptx", f"kernel {name}", "grid %d %d %d" % tuple(entry["grid"]),
            "block %d %d %d" % tuple(entry["block"]), f"smem {int(entry.get('dynamic_shared_bytes', 0))}"]
    for pname in entry["parameter_order"]:
        if pname in buffers:
            buffers[pname].tofile(d / f"in_{pname}.bin")
            spec.append(f"buf in_{pname}.bin {buffers[pname].nbytes} out_{pname}.bin")
        else:
            spec.append("scalar " + scalars[pname].tobytes().hex())
    (d / "spec.txt").write_text("\n".join(spec) + "\n")
    env = common.wine_env({"MOCKCUDA_LOG": "mockcuda.log", "MOCKCUDA_DUMP": "dump"})
    if variant == "gshared":
        env["ZLUDA_SHARED_MEMORY_LIMIT"] = "0"
    try:
        p = subprocess.run([WINE, "krun.exe", "spec.txt"], cwd=d, env=env, capture_output=True, text=True, timeout=900)
        stdout, rc = p.stdout.strip(), p.returncode
    except subprocess.TimeoutExpired:
        return {"name": label, "status": "timeout"}
    log = (d / "mockcuda.log").read_text(errors="replace") if (d / "mockcuda.log").exists() else ""
    notes = [l.split("\t", 3)[3][:300] for l in log.splitlines()
             if "\texec\t" in l and any(x in l for x in ("fault", "stuck", "error", "over_limit", "not_found", "refused",
                                                          "unusable", "inactive_lane_reads=", "not modelled", "args_size"))
             and "inactive_lane_reads=0" not in l]
    rec = {"name": label, "exit": rc, "stdout": stdout[-200:], "notes": notes}
    if stdout.splitlines()[-1:] != ["ok"]:
        rec["status"] = "driver_error"
        return rec
    got = {k: np.fromfile(d / f"out_{k}.bin", dtype=expected[k].dtype).reshape(expected[k].shape) for k in expected}
    sensitive = entry.get("device_specific") or []
    loosened = [k for k, w in expected.items() if sensitive and w.dtype.kind == "f"]
    exact = {k: v for k, v in expected.items() if k not in loosened}
    same, why = validate_mod.compare(exact, {k: got[k] for k in exact})
    worst_all = 0.0
    for key in loosened:
        want, mine = expected[key].astype(np.float64), got[key].astype(np.float64)
        finite = np.isfinite(want) & np.isfinite(mine)
        nan_both = np.isnan(want) & np.isnan(mine)
        scale = np.maximum(np.abs(want), np.finfo(np.float32).tiny)
        rel = np.where(finite, np.abs(mine - want) / scale, 0.0)
        worst = float(rel.max()) if rel.size else 0.0
        worst_all = max(worst_all, worst)
        if not (bool(np.all(finite | nan_both | (want == mine))) and worst <= 2.0 ** -20):
            same, why = False, (why + "; " if why else "") + f"{key}: max relative error {worst:.3e}"
    rec["status"] = "ok" if same else "WRONG_RESULT"
    if loosened:
        rec["tolerance"] = worst_all
    if not same:
        rec["detail"] = str(why)[:400]
    if variant == "gshared":
        rec["variant_launched"] = "shared_in_global" in log
        if same and not rec["variant_launched"]:
            rec["status"] = "VARIANT_NOT_USED"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--corpus", default="", help="an unpacked corpus (default: the translator package's corpus.zip)")
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default="lifted,rewritten,gshared")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    common.build_driver(out)
    common.build_krun(out)
    common.wine_prefix(common.wine_env())
    if a.corpus:
        corpus = Path(a.corpus)
    else:
        with zipfile.ZipFile(PACKAGE / "corpus.zip") as z:
            z.extractall(out / "corpus")
        corpus = out / "corpus"
    if not (corpus / "manifest.json").exists():
        corpus = corpus / "corpus"
    manifest = json.loads((corpus / "manifest.json").read_text())
    runs = planned_runs(manifest, shared_in_global=True)
    want_variants = set(a.variants.split(","))
    only = set(filter(None, a.only.split(",")))
    runs = [(e, l) for e, l in runs if (l.partition("@")[2] or "lifted") in want_variants and (not only or e["name"] in only)]
    builder = common.start_builder(out, out / "nvcuda.dll")
    results = []
    try:
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
            futs = {ex.submit(run_one, out, corpus, e, l): l for e, l in runs}
            for fut in concurrent.futures.as_completed(futs):
                try:
                    r = fut.result()
                except Exception as e:  # noqa: BLE001
                    r = {"name": futs[fut], "status": "harness_error", "detail": repr(e)[:300]}
                results.append(r)
                if r["status"] != "ok" or r.get("notes"):
                    print(f"{r['status']:16s} {r['name']:34s} {r.get('detail', '')[:150]} {r.get('stdout', '')[-80:] if r['status'] != 'ok' and r['status'] != 'WRONG_RESULT' else ''} {(r.get('notes') or [''])[0][:160]}", flush=True)
    finally:
        common.stop_builder(out, builder)
    results.sort(key=lambda r: r["name"])
    (out / "results.json").write_text(json.dumps(results, indent=1))
    c = collections.Counter(r["status"] for r in results)
    print(f"{len(results)} runs: {dict(c)}")
    return 0 if set(c) <= {"ok"} else 1


if __name__ == "__main__":
    sys.exit(main())
