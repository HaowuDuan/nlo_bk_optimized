"""Run a two-column x0=1 dipole through the same resumable BK and DIS pipeline."""

import argparse
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from .runtime import HERE
from .pipeline import write
from .export import export


def initial(path):
    lines = [l.split("#", 1)[0].replace(",", " ").strip() for l in path.read_text().splitlines()]
    lines = [l for l in lines if l]
    if lines and lines[0].lower().split() in (["r", "n"], ["r", "n(r)"]):
        lines = lines[1:]
    data = np.loadtxt(lines, ndmin=2)
    if len(data) < 10 or data.shape[1] != 2 or not np.isfinite(data).all():
        raise ValueError("Need at least ten finite (r,N) rows")
    x, n = data.T
    if x[0] <= 0 or np.any(np.diff(x) <= 0) or n.min() < 0 or n.max() > 1:
        raise ValueError("Need strictly increasing positive r and 0 <= N <= 1")
    r = np.load(HERE / "data/r.npy")
    if len(x) == len(r) and np.allclose(x, r, rtol=1.0e-12, atol=0):
        return r, n, "native"
    # Avoid an artificial zero at the first point due to decimal round-off.
    if x[0] > r[0] * (1 + 1.0e-12) or x[-1] < r[-1] * (1 - 1.0e-12):
        raise ValueError("Provide dipole data covering the full native interval [1e-6,1e3] GeV^-1")
    q = np.log(np.clip(r, x[0], x[-1]))
    if n.min() > 0:
        v = np.exp(PchipInterpolator(np.log(x), np.log(n))(q))
        mode = "log N in log r (PCHIP)"
    else:
        v = PchipInterpolator(np.log(x), n)(q)
        mode = "N in log r (PCHIP)"
    return r, np.clip(v, 0, 1), mode


def native_outputs(out):
    import torch
    from nlo_torch.dipole.table import DipoleTable, save_bk_table
    from nlo_batch.spectrum import spectra

    with np.load(out / "batch_000000/bk.npz") as z:
        r, y, n, c, ids = (z[k] for k in ("r", "y", "N", "C2", "run_ids"))
    if n.shape != (1, 61, 571):
        raise ValueError("Single-dipole export requires one trajectory")
    write(out / "evolution.npz", r=r, y=y, N=n[0], x0=1.0, C2=c[0])
    save_bk_table(
        out / "evolution.dat", DipoleTable(*(torch.from_numpy(x) for x in [r, y, n[0]]), 1.0)
    )

    def table(name, label, grid, values):
        header = label + "," + ",".join(f"Y={v:.1f}" for v in y)
        np.savetxt(
            out / name, np.column_stack([grid, values.T]), delimiter=",", header=header, comments=""
        )

    table("N_r.csv", "r_GeV_inverse", r, n[0])
    if n.min() > 0:
        s = spectra(r, y, n)
        write(out / "spectra.npz", run_ids=ids, **s)
        table("fourier.csv", "k_GeV", s["k"], s["S"][0])
    else:
        print("Skipped log-N Fourier transform because N contains zeros", file=sys.stderr)
    tmp = out / "cross_sections.csv.tmp"
    tmp.unlink(missing_ok=True)
    export(out / "results.npz", tmp)
    tmp.replace(out / "cross_sections.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ic-data", type=Path, required=True)
    p.add_argument("--C2", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-id", type=int, default=0)
    p.add_argument("--method", choices=("rk23", "rk2"), default="rk23")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if not np.isfinite(a.C2) or a.C2 <= 0:
        p.error("C2 must be positive and finite")
    r, n, mode = initial(a.ic_data)
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    source = out / "initial.npz"
    info = out / "input.json"
    data = dict(
        C2=a.C2,
        run_id=a.run_id,
        x0=1.0,
        interpolation=mode,
        sha256=hashlib.sha256(a.ic_data.read_bytes()).hexdigest(),
    )
    if info.exists() and json.loads(info.read_text()) != data:
        p.error("Different dipole or parameters in output folder")
    arrays = dict(r=r, N1=n[None], C2=[a.C2], x0=1.0, run_ids=[a.run_id])
    if source.exists():
        with np.load(source) as old:
            for k, v in arrays.items():
                np.testing.assert_array_equal(old[k], v)
    else:
        if (out / "manifest.json").exists():
            p.error("Use a new directory for a new input")
        write(source, **arrays)
    write(info, **data)
    print(source, mode)
    if not a.prepare_only:
        subprocess.run(
            [
                sys.executable,
                "-Bu",
                "-m",
                "nlo_batch.pipeline",
                str(source),
                str(out),
                "--method",
                a.method,
            ],
            check=True,
        )
        native_outputs(out)


if __name__ == "__main__":
    main()
