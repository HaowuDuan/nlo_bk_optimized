"""Transform initial conditions or evolved tables to signed momentum-space dipoles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nlo_torch.bk.initial_conditions import ICDataFile
from nlo_torch.dipole.table import load_bk_table
from nlo_torch.numerics.momentum import fourier_bessel


def _load(spec):
    label, source = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
    rapidity = None
    if ":" in source:
        source, y = source.rsplit(":", 1)
        rapidity = float(y)
    path = Path(source)
    if path.suffix == ".npz":
        with np.load(path) as data:
            r = np.array(data["r"] if "r" in data else data["r_grid"])
            N = np.array(data["N"])
            y = (
                np.array(data["y"] if "y" in data else data["Y"])
                if "y" in data or "Y" in data
                else np.array([0.0])
            )
    elif "###" in path.read_text()[:1000]:
        table = load_bk_table(path)
        r, N, y = table.r.numpy(), table.N.numpy(), table.y.numpy()
    else:
        initial = ICDataFile(path, device="cpu")
        r, N, y = initial.r.numpy(), initial.N.numpy(), np.array([0.0])
    N = np.atleast_2d(N)
    y = np.atleast_1d(y)
    if N.shape[0] != len(y):
        raise ValueError(f"{path}: rapidities do not match amplitude slices")
    if rapidity is None:
        indices = range(len(y))
    else:
        index = int(np.argmin(abs(y - rapidity)))
        if abs(y[index] - rapidity) > 1e-8:
            raise ValueError(f"{path}: no slice at Y={rapidity}")
        indices = [index]
    return [(f"{label}:Y={y[i]:g}", r, N[i]) for i in indices]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="[label=]file.dat or file.npz[:Y]")
    parser.add_argument("--rmax", type=float)
    parser.add_argument("--kmin", type=float, default=0.01)
    parser.add_argument("--kmax", type=float, default=100.0)
    parser.add_argument("--points", type=int, default=801)
    parser.add_argument("--panels", type=int, default=8192)
    parser.add_argument("--moment-order", type=int, default=24)
    parser.add_argument("--spline-degree", type=int, choices=(3, 5, 7), default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.kmin < args.kmax or args.points < 2:
        parser.error("require 0<kmin<kmax and at least two k points")
    curves = [curve for spec in args.inputs for curve in _load(spec)]
    k = np.geomspace(args.kmin, args.kmax, args.points)
    report, columns = {}, [k]
    for label, r, N in curves:
        transform = fourier_bessel(
            r,
            N,
            k,
            rmax=args.rmax,
            panels=args.panels,
            moment_order=args.moment_order,
            spline_degree=args.spline_degree,
        )
        columns.append(transform)
        signs = np.sign(transform)
        changes = np.flatnonzero(signs[1:] * signs[:-1] < 0)
        report[label] = {
            "min": float(transform.min()),
            "max": float(transform.max()),
            "negative_points": int((transform < 0).sum()),
            "zero_crossing_brackets": [[float(k[i]), float(k[i + 1])] for i in changes],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.out.with_suffix(".csv"),
        np.column_stack(columns),
        delimiter=",",
        header=",".join(["k_GeV"] + [label for label, _, _ in curves]),
        comments="",
    )
    metadata = {
        "transform": "2*pi integral_0^rmax r dr J0(kr) [1-N(r)]; signed, no Fourier clipping",
        "kmin": args.kmin,
        "kmax": args.kmax,
        "points": args.points,
        "panels": args.panels,
        "moment_order": args.moment_order,
        "spline_degree": args.spline_degree,
        "interpolation": "interpolating spline of ln N in ln r; no filtering",
        "rmax": args.rmax,
        "curves": report,
    }
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    if not args.no_plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for (label, _, _), values in zip(curves, columns[1:], strict=True):
            ax[0].plot(k, values, label=label)
            ax[1].plot(k, values, label=label)
        ax[0].set(xscale="log", yscale="symlog", xlabel="k [GeV]", ylabel="S tilde(k) [GeV^-2]")
        ax[0].set_yscale("symlog", linthresh=1e-11)
        ax[1].set(xscale="log", xlabel="k [GeV]", ylabel="k^2 S tilde(k)")
        for line, values in zip(ax[1].lines, columns[1:], strict=True):
            line.set_ydata(k * k * values)
        ax[1].set_yscale("symlog", linthresh=1e-9)
        for axis in ax:
            axis.axhline(0, color="black", lw=0.6)
            axis.grid(alpha=0.25)
        ax[0].legend(fontsize=7)
        fig.savefig(args.out.with_suffix(".png"), dpi=180)
        fig.savefig(args.out.with_suffix(".pdf"))
        plt.close(fig)
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
