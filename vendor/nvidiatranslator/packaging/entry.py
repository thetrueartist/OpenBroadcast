"""Entry point of the frozen `sasslift` executable (see build_exe.py)."""
import sys

from sasslift.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
