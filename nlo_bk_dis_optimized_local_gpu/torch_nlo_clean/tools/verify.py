"""Compare a default three-row run to the archived RK2(3) and paired DIS calculations."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    with np.load(ROOT / "examples/expected_3.npz") as z:
        reference = dict(z)
    with np.load(folder / "results.npz") as z:
        if z["method"] != "rk23" or z["sampling"] != "radial" or z["draws"] != 17:
            raise ValueError("Expected the default RK23 + radial example")
        np.testing.assert_array_equal(z["run_ids"], reference["run_ids"])
        np.testing.assert_array_equal(z["C2"], reference["C2"])
        m = {}
        for key in ("unit", "FT", "FL", "MC_error"):
            q = reference[key]
            v = z[key]
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite " + key)
            np.testing.assert_allclose(v, q, rtol=2.0e-8, atol=2.0e-12)
            m[key] = dict(max_abs=float(abs(v - q).max()), max_rel=float(abs(v / q - 1).max()))
    blocks = []
    for file in sorted(folder.glob("batch_*/bk.npz")):
        with np.load(file) as z:
            if z["points"] != 500000 or z["seed"] != 7 or z["x0"] != 1.0:
                raise ValueError("Wrong BK settings")
            np.testing.assert_array_equal(z["r"], reference["r"])
            np.testing.assert_allclose(z["y"], reference["y"], rtol=0.0, atol=1.0e-12)
            blocks.append(z["N"])
    n = np.concatenate(blocks)
    if n.dtype != np.float64 or not np.isfinite(n).all():
        raise ValueError("Invalid BK result")
    np.testing.assert_allclose(n, reference["N"], rtol=1.0e-8, atol=1.0e-11)
    m["N"] = dict(
        max_abs=float(abs(n - reference["N"]).max()),
        max_rel=float(abs(n / reference["N"] - 1).max()),
    )
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(verify(p.parse_args().folder), indent=2, allow_nan=False))
