"""Replays every snapshot in a folder (sampled blocks) and prints one line each.
    sweep.py <snap dir> [--jobs N] [--blocks K]"""
import concurrent.futures, subprocess, sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay, builder
PY = sys.executable
HERE = Path(__file__).resolve().parent

def one(before: Path, nb: int) -> str:
    s = replay.read_before(before)
    n = s["grid"][0] * s["grid"][1] * s["grid"][2]
    blocks = sorted({0, n // 3, n // 2, (2 * n) // 3, n - 1})[:nb] if n > 1 else [0]
    dump = s["dump"].replace("\\", "/")
    image = Path(dump[2:] if dump[1:2] == ":" else dump).read_bytes()
    has_ptx = bool(builder.split_image(image)[0])
    out = []
    for mode in (["--original"] if has_ptx else []) + [[]]:
        mode = [mode] if isinstance(mode, str) else mode
        try:
            p = subprocess.run([PY, str(HERE / "replay.py"), str(before), "--blocks", ",".join(map(str, blocks)), *mode],
                               capture_output=True, text=True, timeout=1500)
            last = (p.stdout.strip().splitlines() or ["?"])[-1]
            detail = next((l.strip() for l in p.stdout.splitlines() if "stopped" in l or ("differ" in l and " 0 differ" not in l)), "")
            if p.returncode not in (0, 1, 2):
                last = "CRASH " + (p.stderr.strip().splitlines() or ["?"])[-1][:200]
        except subprocess.TimeoutExpired:
            last, detail = "TIMEOUT", ""
        out.append(f"{'orig' if mode else ('ptx ' if has_ptx else 'lift')}: {last[:60]} {detail[:230]}")
        if last.startswith("AGREE"):
            break
    return f"{before.stem} {s['kernel'][:70]:70s} {'x'.join(map(str, s['grid'])):>10s} | " + " || ".join(out)

if __name__ == "__main__":
    d = Path(sys.argv[1])
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 3
    nb = int(sys.argv[sys.argv.index("--blocks") + 1]) if "--blocks" in sys.argv else 3
    snaps = sorted(p for p in d.glob("*.before") if p.with_suffix(".after").exists())
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for line in ex.map(lambda p: one(p, nb), snaps):
            print(line, flush=True)
