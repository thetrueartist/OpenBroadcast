"""Moved to openbroadcast/validation/quality.py (the installed app's hardware test uses it too)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openbroadcast.validation.quality import *  # noqa: E402,F401,F403
from openbroadcast.validation.quality import (CLEAN, SR, activity, align, main, mix, noise, read,  # noqa: E402,F401
                                              score, si_sdr, write)

if __name__ == "__main__":
    sys.exit(main())
