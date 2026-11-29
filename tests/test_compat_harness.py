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
