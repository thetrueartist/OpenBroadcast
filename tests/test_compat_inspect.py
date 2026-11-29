import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "compat" / "inspect_install.py"


def test_inventory_reports_metadata_only(tmp_path):
    root = tmp_path / "install"
    root.mkdir()
    (root / "denoiser_48k.trtpkg").write_bytes(b"ptrt" + bytes(range(256)) * 64)
    (root / "random.trtpkg").write_bytes(__import__("os").urandom(65536))
    (root / "notes.txt").write_text("hello")
    out = tmp_path / "report"
    subprocess.run([sys.executable, str(SCRIPT), str(root), "--out", str(out)], check=True)
    rep = json.loads((tmp_path / "report.json").read_text())
    by_name = {Path(f["path"]).name: f for f in rep["files"]}
    assert by_name["denoiser_48k.trtpkg"]["format"].startswith("TensorRT")
    assert "high-entropy" in by_name["random.trtpkg"]["format"]
    assert len(by_name["notes.txt"]["sha256"]) == 64
    # the report must not carry file contents
    assert "hello" not in (tmp_path / "report.json").read_text()
    assert "denoiser_48k.trtpkg" in (tmp_path / "report.md").read_text()
