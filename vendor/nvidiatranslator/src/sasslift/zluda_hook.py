"""The script ZLUDA's load-time translation hook runs: `<python> <this file> --stdin`.

ZLUDA (with zluda/patches/0003) pipes each GPU module it cannot load as PTX through the script named
by ZLUDA_SASS_TRANSLATOR and compiles the PTX that comes back. Point that variable at this file:

    ZLUDA_SASS_TRANSLATOR=$(sasslift zluda-hook-path)

It works whether the package is installed or used from a source checkout.
"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sasslift.translate_module import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
