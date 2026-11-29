"""Download all models into ./models (used by the Windows build to bundle them)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["OPENBROADCAST_MODELS"] = os.path.join(ROOT, "models")

from openbroadcast.core import models  # noqa: E402

res = models.ensure_all()
for k, p in res.items():
    print(k, "OK" if p else "FAILED", p or "")
sys.exit(0 if all(res.values()) else 1)
