import json
import os
import stat
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "compat" / "afx_harness.py"
PROBE = ROOT / "compat" / "trtpkg_probe.py"

FAKE_DEMO = r'''#!{py}
import sys, wave
cfg = dict(l.split(" ", 1) for l in open(sys.argv[2]).read().splitlines() if l)
if "fail" in cfg["model"]:
    print("NvAFX_Load() failed. Status = CUDA_ERROR", file=sys.stderr); sys.exit(3)
src = wave.open(cfg["input_wav"]); frames = src.readframes(src.getnframes())
dst = wave.open(cfg["output_wav"], "wb"); dst.setparams(src.getparams()); dst.writeframes(frames); dst.close()
print("done")
'''


def write_wav(path, x, sr=48000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


@pytest.mark.skipif(os.name == "nt", reason="fake demo uses a shebang")
def test_harness_run_compare_and_failure(tmp_path):
    demo = tmp_path / "effects_demo"
    demo.write_text(FAKE_DEMO.replace("{py}", sys.executable))
    demo.chmod(demo.stat().st_mode | stat.S_IEXEC)
    rng = np.random.default_rng(0)
    wav = tmp_path / "in.wav"
    write_wav(wav, 0.1 * rng.standard_normal(48000))
    good, bad = tmp_path / "denoiser_48k.trtpkg", tmp_path / "fail.trtpkg"
    good.write_bytes(b"x" * 64)
    bad.write_bytes(b"y" * 64)
    runs = tmp_path / "runs"
    base = [sys.executable, str(HARNESS), "run", "--demo", str(demo), "--input", str(wav), "--runs", str(runs)]
    subprocess.run(base + ["--model", str(good), "--tag", "ref"], check=True)
    subprocess.run(base + ["--model", str(good), "--tag", "cand"], check=True)
    subprocess.run(base + ["--model", str(bad), "--tag", "broken"], check=True)
    ref = json.loads((runs / "ref" / "run.json").read_text())
    broken = json.loads((runs / "broken" / "run.json").read_text())
    assert ref["exit_code"] == 0 and ref["output_present"]
    assert broken["exit_code"] == 3 and not broken["output_present"]
    assert any("CUDA_ERROR" in ln for ln in broken["error_lines"])
    assert "effect_version 1" in (runs / "ref" / "config.txt").read_text()
    subprocess.run([sys.executable, str(HARNESS), "compare", str(runs / "ref"), str(runs / "cand")], check=True)
    cmp = json.loads((runs / "cand" / "compare_vs_ref.json").read_text())
    assert cmp["bit_identical"] and cmp["lag_samples"] == 0


def test_trace_summary(tmp_path):
    d = tmp_path / "zluda"
    d.mkdir()
    (d / "log.txt").write_text("cuInit(0) -> CUDA_SUCCESS\ncuModuleLoadData(...) -> CUDA_ERROR_NOT_SUPPORTED\n")
    subprocess.run([sys.executable, str(HARNESS), "trace-summary", str(d)], check=True)
    rep = json.loads((d / "trace_summary.json").read_text())
    assert dict(rep["top_calls"])["cuModuleLoadData"] == 1
    assert any("NOT_SUPPORTED" in ln for ln in rep["error_lines"])


def test_probe_does_not_take_a_short_stream_in_random_bytes_for_compression(tmp_path):
    """Random bytes happen to be a short deflate stream once in a few hundred files: at the start of
    the file, or behind the two bytes of a zlib header somewhere in it, where they go on as anything."""
    import zlib
    rng = np.random.default_rng(4)
    noise = rng.integers(0, 256, 1_600_000, dtype=np.uint8).tobytes()
    text = bytes(rng.integers(97, 123, 600, dtype=np.uint8))
    raw = zlib.compressobj(9, zlib.DEFLATED, -15)
    short = raw.compress(text) + raw.flush()
    cut = zlib.compress(text * 3)[:-40]                  # no checksum, no end: then random bytes
    assert len(zlib.decompressobj(-15).decompress(short + noise)) == 600
    assert len(zlib.decompressobj().decompress(cut)) >= 256
    (tmp_path / "start.trtpkg").write_bytes(short + noise)
    (tmp_path / "inside.trtpkg").write_bytes(noise[:800_000] + cut)
    # the same streams whole are compression
    (tmp_path / "whole.trtpkg").write_bytes(short)
    (tmp_path / "checked.trtpkg").write_bytes(noise[:800_000] + zlib.compress(text) + noise[800_000:])
    subprocess.run([sys.executable, str(PROBE), str(tmp_path), "--out", str(tmp_path / "rep")], check=True)
    said = {Path(f["file"]).name: " ".join(f["observations"])
            for f in json.loads((tmp_path / "rep.json").read_text())["files"]}
    assert "indistinguishable from random" in said["start.trtpkg"], said["start.trtpkg"]
    assert "indistinguishable from random" in said["inside.trtpkg"], said["inside.trtpkg"]
    assert "raw_deflate" in said["whole.trtpkg"] and "zlib streams inflate" in said["checked.trtpkg"]


def test_probe_separates_cipher_like_from_compressed(tmp_path):
    import zlib
    w = (np.random.default_rng(1).standard_normal(400_000) * 0.05).astype(np.float32).tobytes()
    (tmp_path / "rand.trtpkg").write_bytes(os.urandom(len(w)))
    (tmp_path / "zl.trtpkg").write_bytes(b"HDR!" + bytes(60) + zlib.compress(w, 9))
    (tmp_path / "raw.trtpkg").write_bytes(b"HDR!" + bytes(60) + w)
    out = tmp_path / "rep"
    subprocess.run([sys.executable, str(PROBE), str(tmp_path), "--out", str(out)], check=True)
    files = {Path(f["file"]).name: f for f in json.loads((tmp_path / "rep.json").read_text())["files"]}
    assert any("indistinguishable from random" in o for o in files["rand.trtpkg"]["observations"])
    assert any("zlib" in o for o in files["zl.trtpkg"]["observations"])
    assert not any("indistinguishable" in o for o in files["zl.trtpkg"]["observations"])
    assert any("float weights" in o for o in files["raw.trtpkg"]["observations"])


def test_prepare_flattens_redistributable(tmp_path):
    src = tmp_path / "x" / "nv" / "bin"
    (src / "external" / "cuda" / "bin").mkdir(parents=True)
    (src / "models").mkdir()
    (src / "NVAudioEffects.dll").write_bytes(b"MZ")
    (src / "external" / "cuda" / "bin" / "cublas64_12.dll").write_bytes(b"MZ")
    (src / "models" / "denoiser_48k.trtpkg").write_bytes(b"NVnn")
    out = tmp_path / "rt"
    subprocess.run([sys.executable, str(HARNESS), "prepare", "--redist", str(tmp_path / "x"), "--out", str(out)],
                   check=True)
    assert (out / "NVAudioEffects.dll").exists() and (out / "cublas64_12.dll").exists()
    assert (out / "models" / "denoiser_48k.trtpkg").exists()


def test_exit_codes_are_decoded():
    sys.path.insert(0, str(ROOT / "compat"))
    from afx_harness import describe_exit
    assert "DLL_NOT_FOUND" in describe_exit(-1073741515)
    assert "DLL_NOT_FOUND" in describe_exit(0xC0000135)
    assert describe_exit(0) == "success"


def test_run_matrix_summarises_the_translator_log(tmp_path):
    import json
    import run_matrix
    log = tmp_path / "sass_translator.jsonl"
    log.write_text("\n".join([
        json.dumps({"status": "translated", "sha256": "a", "seconds": 0.5,
                    "kernels": [{"name": "k1", "ok": True}, {"name": "k2", "ok": True}]}),
        json.dumps({"status": "partial", "sha256": "b", "seconds": 0.25,
                    "kernels": [{"name": "k3", "ok": True}, {"name": "k4", "ok": False, "error": "R2P not translated"}]}),
        json.dumps({"status": "translated", "sha256": "a", "seconds": 0.5,
                    "kernels": [{"name": "k1", "ok": True}, {"name": "k2", "ok": True}]}),
        "cannot start the translator: not found",
    ]) + "\n")
    s = run_matrix.translator_summary(log)
    assert s["translations"] == {"translated": 2, "partial": 1}
    assert s["distinct_modules"] == 2 and s["kernels_ok"] == 5 and s["kernels_refused"] == 1
    assert dict(s["reasons"])["R2P not translated"] == 1
    assert any("cannot start" in r for r, _ in s["reasons"])
    assert run_matrix.translator_summary(tmp_path / "missing.jsonl") == {}


def test_amd_validation_scores_the_success_criteria(tmp_path):
    import json
    import amd_validation
    probes = tmp_path / "probes"
    probes.mkdir()

    def probe(tag, steps):
        (probes / f"probe_nvafx_{tag}.json").write_text(json.dumps(
            {"steps": [{"step": n, "ok": ok, "detail": d} for n, ok, d in steps]}))
    probe("ampere_cc86", [("NvAFX_CreateEffect(denoiser)", True, None),
                          ("NvAFX_Load (decrypt + deserialize + init, inside NVIDIA's code)", True, None),
                          ("NvAFX_Run over the file", True, None), ("output sanity", True, None),
                          ("real time (p99 per-frame time below the frame length)", False,
                           {"p99_ms": 14.0, "frame_ms": 10.0, "median_ms": 6.0})])
    probe("quality_pink_5db", [("denoising quality vs clean reference", True,
                                {"si_sdr_improvement_db": 9.1, "pause_floor_reduction_db": 20.0})])
    (tmp_path / "sass_translator_summary.json").write_text(json.dumps(
        {"kernels_ok": 37, "kernels_refused": 0, "distinct_modules": 37}))
    rows = {c: r for c, r, _ in amd_validation.criteria(tmp_path)}
    assert rows["NVIDIA's runtime initialises on AMD"] == "pass"
    assert rows["The original model loads through NVIDIA's loader"] == "pass"
    assert rows["SASS-only kernels translated at load time"] == "pass"
    assert rows["Genuine inference denoises (quality_pink_5db)"] == "pass"
    assert rows["Genuine inference denoises (quality_fan_0db)"] == "not reached"
    assert rows["Real-time performance"] == "FAIL"
    assert rows["Microphone and speaker effects together"] == "not reached"
    (tmp_path / "runs").mkdir()
    stack_log = tmp_path / "runs" / "zluda_app_stack_cc86.stdout.txt"
    stack = {"status": "ok", "hops": 500, "hop_ms": {"p99": 4.2},
             "replay": {"microphone": {"identical": True}, "speaker": {"identical": True}}}
    stack_log.write_text("loading\n" + json.dumps(stack) + "\n")
    rows = {c: (r, d) for c, r, d in amd_validation.criteria(tmp_path)}
    assert rows["Microphone and speaker effects together"][0] == "pass"
    assert "p99 4.2 ms" in rows["Microphone and speaker effects together"][1]
    stack.update(status="differs", replay={"microphone": {"identical": False}, "speaker": {"identical": True}})
    stack_log.write_text(json.dumps(stack))
    row = {c: (r, d) for c, r, d in amd_validation.criteria(tmp_path)}["Microphone and speaker effects together"]
    assert row[0] == "FAIL" and "differs: microphone" in row[1]
    empty = {c: r for c, r, _ in amd_validation.criteria(tmp_path / "nothing")}
    assert set(empty.values()) == {"not reached"}
