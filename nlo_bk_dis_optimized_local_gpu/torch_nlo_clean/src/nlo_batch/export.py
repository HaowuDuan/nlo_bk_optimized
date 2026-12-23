"""Export all reduced cross sections and their experimental column metadata."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from .runtime import HERE


def export(source, dest):
    rows = json.loads((HERE / "data/kinematics.json").read_text())["rows"]
    dest.parent.mkdir(exist_ok=True, parents=True)
    with np.load(source) as z:
        ids, c, unit, err, ft, fl = (
            z[key] for key in ("run_ids", "C2", "unit", "MC_error", "FT", "FL")
        )
    if (
        unit.shape != err.shape
        or unit.shape != (len(ids), len(rows))
        or ft.shape != fl.shape
        or ft.shape != (len(ids), 330)
    ):
        raise ValueError("Not a complete batch DIS result")
    with dest.open("x", newline="") as f:
        writer = csv.writer(f)
        fields = [
            "column_index",
            "theory_index",
            "observable",
            "sqrts_GeV",
            "xB",
            "Q2_GeV2",
            "y",
            "sigma_exp",
            "error",
        ]
        writer.writerow(["run_id", "C2", *fields, "FT", "FL", "F2", "sigma_unit", "sigma_MC_error"])
        for i, rid in enumerate(ids):
            for j, row in enumerate(rows):
                k = row["theory_index"]
                t, l = ft[i, k], fl[i, k]
                writer.writerow(
                    [rid, c[i], *[row[name] for name in fields], t, l, t + l, unit[i, j], err[i, j]]
                )
    print("CSV", dest, len(rows) * len(ids), "rows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.source, args.output)


if __name__ == "__main__":
    main()
