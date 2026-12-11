"""Compatibility shim: the behavior-cloning trainer now lives in the package (armedit.train.bc; also
`armedit train so100/sort`). Same command line as before:

    python arm/train_bc.py --task sort|stack|transport [--episodes N] [--epochs N] [--hidden N] [--workers N] [--eval N]

and the same default output, models/so100_<task>_bc.pt in this repository.
"""

import sys
from pathlib import Path

from armedit.train.bc import main

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    sys.exit(main(default_models_dir=ROOT / "models"))
