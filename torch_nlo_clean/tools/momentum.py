"""Standalone entry point for the signed Fourier–Bessel transform."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nlo_torch.cli.momentum import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
