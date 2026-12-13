"""Runs the kernel of a snapshot alone in the simulator, with memory at the snapshot's addresses.

    ksnap.py <snapshot .before> <work dir> [--env K=V ...] [--compare]

Writes the memory after the launch to <work dir>/after_<base>.bin; --compare checks it against the
snapshot's own .after (the same kernel inside the full run)."""
import os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common, replay

def main():
    before, work = Path(sys.argv[1]), Path(sys.argv[2])
    envs = [a for i, a in enumerate(sys.argv) if i > 2 and "=" in a]
    s = replay.read_before(before)
    if work.exists(): shutil.rmtree(work)
    (work / "dump").mkdir(parents=True)
    dump = s["dump"].replace("\\", "/"); dump = Path(dump[2:] if dump[1:2] == ":" else dump)
    shutil.copy2(dump, work / "module.bin")
    spec = ["module module.bin", f"kernel {s['kernel']}", "grid %d %d %d" % s["grid"], "block %d %d %d" % s["block"], f"smem {s['smem']}"]
    for base, buf in s["memory"]:
        (work / f"before_{base:x}.bin").write_bytes(bytes(buf))
        spec.append(f"map {base:x} {len(buf)} before_{base:x}.bin after_{base:x}.bin")
    for p in s["params"]:
        spec.append("scalar " + p.hex())
    (work / "spec.txt").write_text("\n".join(spec) + "\n")
    common.build_driver(work)
    common.build_krun(work)
    env = common.wine_env({"MOCKCUDA_LOG": "mockcuda.log", "MOCKCUDA_DUMP": "dump"})
    env.update(dict(e.split("=", 1) for e in envs))
    common.wine_prefix(env)
    b = common.start_builder(work, work / "nvcuda.dll")
    try:
        p = subprocess.run([common.WINE, "krun.exe", "spec.txt"], cwd=work, env=env, capture_output=True, text=True, timeout=3000)
    finally:
        common.stop_builder(work, b)
    print("krun:", p.stdout.strip()[-200:])
    for l in (work / "mockcuda.log").read_text(errors="replace").splitlines():
        if "\texec\t" in l and any(k in l for k in ("fault", "ran", "stuck", "error", "inactive")):
            print("  ", l.split("\t", 2)[2][:300])
    if "--compare" in sys.argv:
        after = replay.read_memory(open(before.with_suffix(".after"), "rb"))
        diff = 0
        for base, buf in after:
            mine = (work / f"after_{base:x}.bin").read_bytes()
            if mine != bytes(buf):
                diff += sum(x != y for x, y in zip(mine, bytes(buf)))
        print("bytes different from the full run:", diff)

if __name__ == "__main__":
    main()
