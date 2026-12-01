"""Tests for compat/mockcuda (the GPU-less CUDA driver used to observe NVIDIA's runtime under Wine)."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "compat" / "mockcuda"
sys.path.insert(0, str(MOCK))

import gen_tables  # noqa: E402
import run_mock  # noqa: E402


def test_integrity_hash_matches_zluda_vectors(tmp_path):
    if not shutil.which("gcc"):
        pytest.skip("gcc not available")
    exe = tmp_path / "t"
    subprocess.run(["gcc", "-O2", "-o", str(exe), str(MOCK / "tests" / "test_integrity.c"), str(MOCK / "integrity.c")],
                   check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    assert r.stdout.count("ok") == 3


def test_process_table_parser():
    text = '''match (name, flag) {
    (b"cuMemAlloc", 0) => {
        if version >= 3020 {
            return cuMemAlloc_v2 as _;
        }
        if version >= 2000 {
            return cuMemAlloc as _;
        }
        usize::MAX as _
    }
    _ => 0usize as _
}'''
    assert gen_tables.parse_process_table(text) == [("cuMemAlloc", 0, 3020, "cuMemAlloc_v2"),
                                                     ("cuMemAlloc", 0, 2000, "cuMemAlloc")]


def test_generated_tables_match_source():
    impl = set(gen_tables.implemented((MOCK / "nvcuda_mock.c").read_text()))
    assert {"cuInit", "cuGetProcAddress_v2", "cuGetExportTable", "cuLinkAddData_v2", "cuModuleLoadData"} <= impl
    exports = (MOCK / "nvcuda.def").read_text().splitlines()[2:]
    direct = {e.strip() for e in exports if "=" not in e}
    stubbed = {e.split("=")[0].strip() for e in exports if "=" in e}
    assert direct == impl, "re-run gen_tables.py after changing nvcuda_mock.c"
    assert not (direct & stubbed)
    header = (MOCK / "proc_table.h").read_text()
    for name in impl:
        assert f'{{"{name}", (void *){name}, 1}}' in header


def test_parse_log_and_render(tmp_path):
    log = tmp_path / "mockcuda.log"
    dump = tmp_path / "dump"
    dump.mkdir()
    elf = bytearray(0x40)
    elf[:4] = b"\x7fELF"
    elf[4] = 2
    elf[0x30:0x34] = (0x560556).to_bytes(4, "little")
    (dump / "00003_cuModuleLoadData.bin").write_bytes(bytes(elf))
    log.write_text("\n".join([
        "0\t0\tmockcuda\tstart",
        "1\t7\tcuGetExportTable\tCUDART_INTERFACE",
        "2\t7\tcuGetExportTable\tUNKNOWN\tdeadbeef",
        "3\t7\tmodule\tcuModuleLoadData\tid=3\tkind=elf\tsize=64\tdump=mockcuda_dump\\00003_cuModuleLoadData.bin",
        "4\t7\tmodule\tcuModuleLoadFatBinary\tid=4\tkind=fatbin\tsize=99\tdump=mockcuda_dump\\00004_x.bin",
        "5\t7\tcuModuleGetFunction\tmod=3\t__myl_MulSum_0xabc",
        "6\t7\tcuModuleGetFunction\tmod=4\t_ZN15genericReformat4copyEv",
        "7\t7\tlaunch\tcuLaunchKernel\tmod=3\t__myl_MulSum_0xabc\tgrid=1,1,1\tblock=32,1,1\tsmem=0",
        "8\t7\tlaunch\tcuLaunchKernel\tmod=4\t_ZN15genericReformat4copyEv\tgrid=1,1,1\tblock=32,1,1\tsmem=0",
        "9\t7\tlaunch\tcuLaunchKernel\tmod=4\t_ZN15genericReformat4copyEv\tgrid=1,1,1\tblock=32,1,1\tsmem=0",
        "10\t7\tUNIMPLEMENTED\tcuTexObjectCreate",
        "11\t7\tcuGraphLaunch",
    ]) + "\n")
    s = run_mock.parse_log(log, dump)
    assert s["export_tables"] == {"CUDART_INTERFACE": 1, "UNKNOWN deadbeef": 1}
    assert s["unimplemented_called"] == {"cuTexObjectCreate": 1}
    assert {"api": "cuModuleLoadData", "kind": "elf", "arch": "sm_86", "count": 1} in s["modules"]
    assert s["myelin_patterns"] == ["__myl_MulSum"]
    assert {"origin": "library", "module_kind": "fatbin", "arch": "-", "count": 2} in s["launches"]
    assert {"origin": "myelin", "module_kind": "elf", "arch": "sm_86", "count": 1} in s["launches"]
    assert s["graph_launches"] == 1
    m = run_mock.milestones("Number of supported devices for this model: 1\nLoading effect ... Done\n")
    assert m["supported_devices"] == "1" and m["load_done"] and not m["processed_all"]
    md = run_mock.render_md({"package": "p", "cc": "86", "milestones": m, "log": s})
    assert "| cuModuleLoadData | elf | sm_86 | 1 |" in md


def test_mock_dll_builds_and_exports(tmp_path):
    if not shutil.which("x86_64-w64-mingw32-gcc"):
        pytest.skip("MinGW-w64 not available")
    dll = run_mock.build_mock(tmp_path)
    pefile = pytest.importorskip("pefile")
    pe = pefile.PE(str(dll))
    names = {e.name.decode() for e in pe.DIRECTORY_ENTRY_EXPORT.symbols if e.name}
    assert {"cuInit", "cuGetProcAddress", "cuGetProcAddress_v2", "cuGetExportTable", "cuModuleLoadData",
            "cuLinkComplete", "cuMemcpyHtoD_v2"} <= names
    assert len(names) > 600
    imports = {i.dll.decode().lower() for i in pe.DIRECTORY_ENTRY_IMPORT}
    assert not any(re.match(r"nv|cu", d) for d in imports)


def test_api_census_reports_called_functions_zluda_lacks(tmp_path):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    z = tmp_path / "zluda" / "zluda" / "src"
    z.mkdir(parents=True)
    (z / "lib.rs").write_text("cuda_function_declarations!(unimplemented, implemented <= [cuInit, cuMemAlloc_v2,],"
                              " implemented_in_function <= [cuGetProcAddress_v2,]);")
    run = tmp_path / "gaze" / "run"
    run.mkdir(parents=True)
    (run / "mockcuda.log").write_text("1\t36\tcalled\tcuInit\n2\t36\tcalled\tcuMemcpy2DAsync_v2\n"
                                      "3\t36\tcuGetProcAddress\tcuGraphCreate\tversion=10000\tflags=0\tcuGraphCreate\n"
                                      "4\t36\tcalled\tcuGetProcAddress_v2\n")
    r = subprocess.run([sys.executable, str(root / "compat" / "mockcuda" / "api_census.py"), "--zluda",
                        str(tmp_path / "zluda"), str(run)], capture_output=True, text=True)
    assert r.returncode == 1
    assert "3 driver functions called; 1 not implemented" in r.stdout
    assert "cuMemcpy2DAsync_v2" in r.stdout and "cuGraphCreate" not in r.stdout   # looked up, never called


def test_width_audit_reads_the_registers_a_lifted_instruction_writes():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compat" / "mockcuda"))
    import width_audit
    body = ["\t// CS2R R6, SRZ", "\tmov.u64 %rd3, 0;", "\tmov.b64 {%r6, %r7}, %rd3;",
            "\t@%p0 mov.b32 %r9, %t1;", "\tst.u32 [%rd2], %r4;", "\tsetp.eq.u32 %q1, %r5, 0;"]
    assert width_audit.written_registers(body) == {6, 7, 9}
