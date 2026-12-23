"""Evolve a sampled dipole on CUDA and transform all rapidity slices together."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from nlo_torch.bk.config import (
    BKConfig,
    ResummationCoupling,
    RunningCouplingLO,
    RunningCouplingNLO,
)
from nlo_torch.bk.evolution import solve_bk
from nlo_torch.bk.initial_conditions import ICDataFile
from nlo_torch.dipole.table import save_bk_table
from nlo_torch.numerics.momentum import fourier_bessel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ic-data", type=Path, required=True, help="two columns: r N(r)")
    parser.add_argument("--C2", type=float, required=True, help="coupling scale for this dipole")
    parser.add_argument("--out", type=Path, default=Path("results/dipole"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--maxy", type=float, default=10.0)
    parser.add_argument("--step", type=float, default=0.2, help="output rapidity interval")
    parser.add_argument("--x0", type=float, default=0.01)
    parser.add_argument("--minr", type=float, help="default: input minimum radius")
    parser.add_argument("--maxr", type=float, help="default: input maximum radius")
    parser.add_argument("--rpoints", type=int, help="radial intervals; default: input log density")
    parser.add_argument("--mcintpoints", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--nf", type=int, choices=(0, 3, 4, 5), default=3)
    parser.add_argument("--active-nf", action="store_true")
    parser.add_argument("--rc-lo", choices=("balitsky", "parent"), default="balitsky")
    parser.add_argument("--rc-nlo", choices=("smallest", "parent"), default="smallest")
    parser.add_argument("--resum-rc", choices=("smallest", "parent"), default="smallest")
    parser.add_argument("--kmin", type=float, default=0.01)
    parser.add_argument("--kmax", type=float, default=100.0)
    parser.add_argument("--kpoints", type=int, default=401)
    parser.add_argument("--panels", type=int, default=8192)
    parser.add_argument(
        "--fourier-skip-boundary",
        action="store_true",
        help="exclude the fixed minimum-r node from Fourier interpolation only",
    )
    args = parser.parse_args(argv)
    scalars = (args.C2, args.maxy, args.step, args.x0, args.kmin, args.kmax)
    if not all(math.isfinite(x) for x in scalars):
        parser.error("all numerical parameters must be finite")
    if args.C2 <= 0 or args.maxy < 0 or args.step <= 0 or args.x0 <= 0:
        parser.error("require C2>0, maxy>=0, step>0, x0>0")
    if not 0 < args.kmin < args.kmax or args.kpoints < 2 or args.panels < 16:
        parser.error("require 0<kmin<kmax, kpoints>=2, panels>=16")
    if args.mcintpoints < 2:
        parser.error("mcintpoints must be at least two")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use a CUDA PyTorch environment or --device cpu")
    initial = ICDataFile(args.ic_data, x0=args.x0, device=args.device)
    minr = initial.min_r if args.minr is None else args.minr
    maxr = initial.max_r if args.maxr is None else args.maxr
    if not math.isfinite(minr) or not math.isfinite(maxr) or not 0 < minr < maxr:
        parser.error("require finite 0<minr<maxr")
    rpoints = args.rpoints
    if rpoints is None:
        rpoints = max(
            5,
            round(
                (initial.r.numel() - 1)
                * math.log(maxr / minr)
                / math.log(initial.max_r / initial.min_r)
            ),
        )
    minimum_intervals = 6 if args.fourier_skip_boundary else 5
    if rpoints < minimum_intervals:
        parser.error(f"rpoints must be at least {minimum_intervals} for Fourier interpolation")
    config = BKConfig(
        MINR=minr,
        MAXR=maxr,
        RPOINTS=rpoints,
        C2=args.C2,
        DE_SOLVER_STEP=args.step,
        MCINTPOINTS=args.mcintpoints,
        NF=args.nf,
        ACTIVE_NF=args.active_nf,
        RC_LO=(
            RunningCouplingLO.PARENT_LO if args.rc_lo == "parent" else RunningCouplingLO.BALITSKY_LO
        ),
        RC_NLO=(
            RunningCouplingNLO.PARENT_NLO
            if args.rc_nlo == "parent"
            else RunningCouplingNLO.SMALLEST_NLO
        ),
        RESUM_RC=(
            ResummationCoupling.RESUM_RC_PARENT
            if args.resum_rc == "parent"
            else ResummationCoupling.RESUM_RC_SMALLEST
        ),
    )
    output_names = ("evolution.dat", "evolution.npz", "N_r.csv", "fourier.csv", "metadata.json")
    if args.ic_data.resolve() in {(args.out / name).resolve() for name in output_names}:
        parser.error("the input dipole must be outside the generated output files")
    input_hash = hashlib.sha256(args.ic_data.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Evolving {rpoints + 1} radii to Y={args.maxy:g} on {args.device} ...", flush=True)
    start = time.perf_counter()
    table = solve_bk(initial, args.maxy, config, device=args.device, seed=args.seed)
    r, y, amplitude = (value.detach().cpu().numpy() for value in (table.r, table.y, table.N))
    evolution_seconds = time.perf_counter() - start
    save_bk_table(args.out / "evolution.dat", table)
    np.savez_compressed(args.out / "evolution.npz", r=r, y=y, N=amplitude, x0=table.x0)
    headers = ",".join(f"Y={value:g}" for value in y)
    np.savetxt(
        args.out / "N_r.csv",
        np.column_stack((r, amplitude.T)),
        delimiter=",",
        header="r_GeV^-1," + headers,
        comments="",
    )
    print(f"Evolution: {evolution_seconds:.3f} s; transforming {len(y)} slices ...", flush=True)
    start = time.perf_counter()
    k = np.geomspace(args.kmin, args.kmax, args.kpoints)
    skip = int(args.fourier_skip_boundary)
    fourier_rmax = float(r[-1])
    spectrum = fourier_bessel(
        r[skip:], amplitude[:, skip:], k, rmax=fourier_rmax, panels=args.panels
    )
    fourier_seconds = time.perf_counter() - start
    np.savetxt(
        args.out / "fourier.csv",
        np.column_stack((k, spectrum.T)),
        delimiter=",",
        header="k_GeV," + headers,
        comments="",
    )
    config_json = {
        key: (value.name if hasattr(value, "name") else value)
        for key, value in asdict(config).items()
    }
    metadata = {
        "input": str(args.ic_data.resolve()),
        "input_sha256": input_hash,
        "x0": table.x0,
        "seed": args.seed,
        "config": config_json,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "evolution_seconds": evolution_seconds,
        "fourier_seconds": fourier_seconds,
        "r_points": len(r),
        "rapidities": y.tolist(),
        "transform": "2*pi integral_0^rmax r dr J0(k*r) [1-N(r,Y)]; signed",
        "fourier": {
            "kmin": args.kmin,
            "kmax": args.kmax,
            "points": args.kpoints,
            "rmax": fourier_rmax,
            "excluded_radial_indices": [0] if skip else [],
            "input_r_points": len(r) - skip,
            "panels": args.panels,
            "moment_order": 24,
            "spline_degree": 5,
            "negative_points_per_Y": (spectrum < 0).sum(axis=1).tolist(),
        },
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Fourier: {fourier_seconds:.3f} s. Saved to {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
