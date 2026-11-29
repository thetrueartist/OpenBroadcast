import os
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_home = tempfile.mkdtemp(prefix="ob_test_home_")
os.environ.setdefault("OPENBROADCAST_HOME", _home)
os.environ.setdefault("OPENBROADCAST_NO_PULSE", "1")


def models_available(*keys):
    from openbroadcast.core import models
    return all(models.is_available(k) for k in keys)


@pytest.fixture
def tmp_state(tmp_path):
    from openbroadcast.core.state import StateStore
    return StateStore(tmp_path / "state.json", autosave=False)
