"""Standalone DIS entry point using this project's relative-rapidity source."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nlo_torch.cli.nlodis import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
