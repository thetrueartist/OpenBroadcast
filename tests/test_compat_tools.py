"""Tests for the compat tools that do not need a GPU or any NVIDIA file."""
import gzip
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPAT = ROOT / "compat"
sys.path.insert(0, str(COMPAT))


def tiny_cuda_elf(kernels: list[str]) -> bytes:
    """Minimal ELF64 with one `.text.<name>` section per kernel (layout only, no code)."""
    names = [b""] + [f".text.{k}".encode() for k in kernels] + [b".shstrtab"]
    strtab = b"\0".join(names) + b"\0"
    offs, pos = [], 0
    for n in names:
        offs.append(pos)
        pos += len(n) + 1
    shnum = len(names)
    data_off = 64
    shoff = data_off + len(strtab)
    shoff += (-shoff) % 8
    ehdr = bytearray(64)
    ehdr[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into("<HHI", ehdr, 16, 2, 190, 1)      # ET_EXEC, EM_CUDA
    struct.pack_into("<Q", ehdr, 0x28, shoff)
    struct.pack_into("<HHHHHH", ehdr, 0x34, 64, 0, 0, 64, shnum, shnum - 1)
    body = bytearray(ehdr) + strtab + bytes(shoff - data_off - len(strtab))
    for i in range(shnum):
        sh = bytearray(64)
        sh_off, sh_size = (data_off, len(strtab)) if i == shnum - 1 else (0, 0)
        struct.pack_into("<IIQQQQ", sh, 0, offs[i], 3 if i == shnum - 1 else 1, 0, 0, sh_off, sh_size)
        body += sh
    return bytes(body)


def fatbin(entries: list[tuple[int, int, bytes]]) -> bytes:
    """CUDA fatbinary container: (kind 1=PTX/2=SASS, arch, payload) uncompressed entries."""
    blob = b""
    for kind, arch, payload in entries:
        payload = payload + bytes((-len(payload)) % 8)
        h = bytearray(64)
        struct.pack_into("<HHIQ", h, 0, kind, 0x101, 64, len(payload))
        struct.pack_into("<I", h, 28, arch)
        blob += bytes(h) + payload
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(blob)) + blob


def test_fatbin_iteration_and_elf_names():
    from fatbin_census import iter_containers, decode_entry
    from kernel_index import elf_kernel_names
    elf = tiny_cuda_elf(["kernA", "kernB"])
    assert elf_kernel_names(elf) == ["kernA", "kernB"]
    fb = fatbin([(2, 86, elf), (1, 86, b".version 7.0\n.target sm_86\n.visible .entry kernA()\n{ret;}\n")])
    blob = b"MZ" + bytes(100) + fb + bytes(64)
    conts = list(iter_containers(blob))
    assert len(conts) == 1 and [e[0] for e in conts[0][1]] == ["SASS", "PTX"]
    k, arch, p, eh, ps = conts[0][1][0]
    assert decode_entry(blob, p, eh, ps)[:4] == b"\x7fELF"


def test_kernel_index_build_and_match(tmp_path):
    elf_a = tiny_cuda_elf(["gemm_sm86"])
    elf_b = tiny_cuda_elf(["only_sass_kernel"])
    lib = tmp_path / "fake_lib.dll"
    lib.write_bytes(b"MZ" + bytes(64)
                    + fatbin([(2, 86, elf_a), (1, 86, b".version 7.0\n.target sm_86\n.visible .entry gemm_sm86()\n{ret;}\n")])
                    + fatbin([(2, 86, elf_b)]))
    idx = tmp_path / "idx.json.gz"
    subprocess.run([sys.executable, str(COMPAT / "kernel_index.py"), "build", str(lib), "--out", str(idx)], check=True)
    data = json.load(gzip.open(idx, "rt"))
    assert data["kernels"]["gemm_sm86"] == {"ptx": [86], "sass": [86]}
    assert data["kernels"]["only_sass_kernel"]["ptx"] == []
    digest = hashlib.sha256(elf_a + bytes((-len(elf_a)) % 8)).hexdigest()
    assert data["modules"][digest]["ptx_covers_all_kernels"] is True
    # a "dumped" module identical to the library's, and a trace mentioning both kernels
    dump = tmp_path / "dump"
    dump.mkdir()
    (dump / "m1.elf").write_bytes(elf_a + bytes((-len(elf_a)) % 8))
    trace = tmp_path / "trace"
    trace.mkdir()
    (trace / "log.txt").write_text("cuModuleGetFunction(name: gemm_sm86)\ncuModuleGetFunction(name: only_sass_kernel)\n")
    out = tmp_path / "match.json"
    subprocess.run([sys.executable, str(COMPAT / "kernel_index.py"), "match", str(idx), "--trace-dir", str(trace),
                    "--modules", str(dump), "--out", str(out)], check=True)
    rep = json.loads(out.read_text())
    assert rep["known_with_ptx"] == ["gemm_sm86"] and rep["known_sass_only"] == ["only_sass_kernel"]
    assert rep["dumped_sass_modules_matching_public_library"][0]["ptx_covers_all_kernels"] is True


def test_cuda_probe_without_a_driver_records_the_failure(tmp_path):
    # In CI there is no CUDA driver: the probe must record that cleanly instead of crashing.
    r = subprocess.run([sys.executable, str(COMPAT / "probes.py"), "cuda", "--out", str(tmp_path), "--tag", "ci"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rec = json.loads((tmp_path / "probe_cuda_ci.json").read_text())
    if rec["steps"][0]["ok"] is False:
        assert rec["verdict"] == "driver library not loadable"


def test_matrix_summary_reports_last_failing_step(tmp_path):
    from run_matrix import summarise
    pj = tmp_path / "probe_nvafx_x.json"
    pj.write_text(json.dumps({"verdict": "model load failed", "steps": [
        {"step": "NvAFX_CreateEffect(denoiser)", "ok": True},
        {"step": "NvAFX_Load", "ok": False, "status": "GPU_UNSUPPORTED"}]}))
    md = summarise(tmp_path, [{"name": "zluda_nvafx_x", "exit_meaning": "success", "probe_json": str(pj)}])
    assert "NvAFX_Load → GPU_UNSUPPORTED" in md and "model load failed" in md


def test_setup_and_matrix_scripts_import():
    import importlib
    for m in ("setup_amd_test", "run_matrix", "probes", "kernel_index"):
        importlib.import_module(m)


def test_mma_probe_host_logic_round_trips_for_every_form():
    import numpy as np
    import probes
    rng = np.random.default_rng(7)
    for name in probes.MMA_FORMS:
        lay, a, b, c, want = probes.mma_fragments(name, rng)
        out = probes.mma_reference_output(name, lay, want, c)
        ok, err = probes.mma_check(name, lay, out, want)
        assert ok, (name, err)
        bad = out.copy()
        if bad.dtype == np.uint32:
            bad[5, 0] ^= np.uint32(0x40000000)  # an exponent bit: a large error for every packing
        else:
            bad[5, 0] += 3.0
        assert not probes.mma_check(name, lay, bad, want)[0], name


def test_mma_probe_ptx_has_expected_operand_counts():
    import probes
    ptx = probes.mma_ptx("m8n8k16.row.col.s32.s8.s8.s32", 1, 1, 2, "s32")
    assert "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%a0}, {%b0}, {%c0, %c1};" in ptx


def test_quality_metrics_on_known_signals():
    import numpy as np
    import quality
    clean = quality.read(quality.CLEAN)
    assert len(clean) > 10 * quality.SR
    for kind in ("pink", "fan", "white"):
        noisy = quality.mix(clean, kind, 5.0)
        assert abs(quality.si_sdr(clean, noisy) - 5.0) < 0.5, kind
    noisy = quality.mix(clean, "pink", 0.0)
    unchanged = quality.score(clean, noisy, noisy)
    assert abs(unchanged["si_sdr_improvement_db"]) < 0.5
    delayed_clean = np.concatenate([np.zeros(480, np.float32), clean])
    perfect = quality.score(clean, noisy, delayed_clean)
    assert perfect["lag_samples"] == 480
    assert perfect["si_sdr_improvement_db"] > 30
    assert perfect["pause_floor_reduction_db"] > 30
