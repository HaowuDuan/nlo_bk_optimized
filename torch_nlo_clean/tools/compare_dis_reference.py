"""Time selected GPU DIS points against an existing C++ CPU reference table."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

import nlo_torch  # noqa: E402
from nlo_torch.coupling import ACTIVE_NF_SCALES  # noqa: E402
from nlo_torch.dipole.amplitude import AmplitudeInterpolation, BKDipole  # noqa: E402
from nlo_torch.dipole.table import load_bk_table  # noqa: E402
from nlo_torch.dis import observables  # noqa: E402
from nlo_torch.dis.config import (  # noqa: E402
    DISConfig,
    DISOrder,
    Quark,
    QuarkType,
    RunningCouplingIRScheme,
    RunningCouplingScheme,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--columns", type=int, nargs="+", default=[246, 393, 412, 432])
    parser.add_argument("--maxeval", type=int, default=2_000_000)
    parser.add_argument("--epsrel", type=float, default=0.001)
    parser.add_argument("--quadrature-points", type=int, default=256)
    parser.add_argument("--nested-points", type=int)
    parser.add_argument("--accurate", action="store_true")
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--cpu-reference-coupling", action="store_true",
                        help="diagnostic: use the reference alpha_s on the portable CUDA path")
    args = parser.parse_args()
    if args.nested_points is None:
        args.nested_points = 128 if args.accurate else 48
    args.reference_dir = args.reference_dir.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.is_available()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    manifest = json.loads((args.reference_dir / "input_manifest.json").read_text())
    fitted = manifest["seeds"][0]
    result_path = args.reference_dir / "results/seed_7/result.csv"
    with result_path.open(newline="") as stream:
        references = {int(row["column_index"]): row for row in csv.DictReader(stream)}
    input_path = args.reference_dir / fitted["input_file"]
    assert sha(input_path) == fitted["input_sha256"]
    table = load_bk_table(input_path, device="cuda", dtype=torch.float32)
    base = DISConfig(
        order=DISOrder.NLO,
        rc_scheme=RunningCouplingScheme.PARENT,
        rc_ir_scheme=RunningCouplingIRScheme.SMOOTH,
        maxr=50,
        C2_alpha=fitted["C2"],
        nf_alphas=4,
        transverse_area=fitted["sigma0_GeVm2"] / 2,
        maxeval=args.maxeval,
        epsrel=args.epsrel,
        cuda_nested_points=args.nested_points,
        cuda_accurate=args.accurate,
        quarks=(Quark(QuarkType.LIGHT, 0.005), Quark(QuarkType.C, 1.4)),
    )
    if args.cpu_reference_coupling:
        # A process-local diagnostic adapter; production source and defaults
        # remain those recorded in source_sha256 below. The local CPU source
        # mc_1p40/nlodis.cpp defines these exact hard 3->4->5 thresholds.
        def reference_alpha_s(r, config):
            constant, lambda3, lambda4, lambda5 = ACTIVE_NF_SCALES
            mu2 = 4 * config.C2_alpha / r.square()
            nf = torch.where(mu2 < 1.4**2, 3, torch.where(mu2 < 4.18**2, 4, 5))
            lam = torch.where(mu2 < 1.4**2, lambda3,
                              torch.where(mu2 < 4.18**2, lambda4, lambda5))
            return 1 / (((33 - 2 * nf) / (12 * math.pi))
                        * torch.log(mu2 / lam.square() + constant))

        observables._alpha_s = reference_alpha_s
        base = replace(base, cuda_fusion=False)
    report = {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "module": nlo_torch.__file__,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "input_sha256": sha(input_path),
        "reference_sha256": sha(result_path),
        "config": asdict(base),
        "source_sha256": {
            str(p.relative_to(Path(nlo_torch.__file__).parent)): sha(p)
            for p in Path(nlo_torch.__file__).parent.rglob("*")
            if p.suffix in (".py", ".cu", ".cuh")
        },
        "known_differences": [
            ("Diagnostic adapter matches the CPU threshold alpha_s and disables "
             "fused LO/dipole kernels; calculation still runs on CUDA tensors."
             if args.cpu_reference_coupling else
             "Production Python/CUDA DIS use the same threshold-matched "
             "variable-flavor smooth alpha_s as the CPU reference."),
            ("CPU uses Cuba/GSL FP64; accurate GPU mode uses endpoint maps, "
             "FP64 UV subtraction and eight correlated scrambled Sobol replicates."
             if args.accurate else
             "CPU uses Cuba/GSL double precision; GPU uses PyTorch Vegas float32 "
             "with nested inner quadrature for qqg I2/I3."),
            "maxeval is a per-sector budget, not the total evaluations per point; "
            "light dipole sectors receive 10 times the configured budget.",
        ],
        "points": [],
    }

    def save():
        (args.out / "results.json").write_text(
            json.dumps(report, indent=2, default=str, allow_nan=False) + "\n"
        )

    # Load CUDA modules before measuring the selected points.
    first = references[args.columns[0]]
    warm_config = replace(base, maxeval=4096, epsrel=1, cuda_nested_points=8)
    warm_start = time.perf_counter()
    for function in (observables.FT, observables.FL):
        function(
            table.r.new_tensor(float(first["Q2_GeV2"])),
            table.r.new_tensor(float(first["xB"])),
            BKDipole(table, AmplitudeInterpolation.SPLINE_LINEAR),
            warm_config,
            seed=args.seed,
            quadrature_points=32,
        )
    torch.cuda.synchronize()
    report["warmup_seconds"] = time.perf_counter() - warm_start
    print(f"Warmup: {report['warmup_seconds']:.3f} s", flush=True)

    active: dict = {}
    for name in ("photon_proton_cross_section_LO_d2b", "sigma_dip_d2b", "sigma_qg_d2b"):
        original = getattr(observables, name)

        def timed(*call_args, _name=name, _original=original, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = _original(*call_args, **kwargs)
            torch.cuda.synchronize()
            item = {
                "polarization": active["polarization"],
                "sector": _name,
                "seconds": time.perf_counter() - start,
                "value_d2b": float(result.value),
                "error_d2b": float(result.error),
                "n_eval": result.n_eval,
                "converged": result.converged,
            }
            active["point"]["sectors"].append(item)
            print(json.dumps({"column": active["point"]["column_index"], **item}), flush=True)
            save()
            return result

        setattr(observables, name, timed)

    for index in args.columns:
        reference = references[index]
        config = base
        if reference["observable"] == "ccbar":
            config = replace(base, quarks=(Quark(QuarkType.C, 1.4),))
        point = {
            "column_index": index,
            "observable": reference["observable"],
            "xB": float(reference["xB"]),
            "Q2": float(reference["Q2_GeV2"]),
            "y": float(reference["y"]),
            "cpu": {key: float(reference[key]) for key in ("FT", "FL", "F2", "sigma_theory")},
            "sectors": [],
        }
        report["points"].append(point)
        active["point"] = point
        dipole = BKDipole(table, AmplitudeInterpolation.SPLINE_LINEAR)
        Q2, x = table.r.new_tensor(point["Q2"]), table.r.new_tensor(point["xB"])
        start = time.perf_counter()
        values, errors = {}, {}
        for name, offset in (("FT", 0), ("FL", 1000)):
            active["polarization"] = name
            torch.cuda.synchronize()
            pol_start = time.perf_counter()
            result = getattr(observables, name)(
                Q2, x, dipole, config, seed=args.seed + offset,
                quadrature_points=args.quadrature_points,
            )
            torch.cuda.synchronize()
            point[f"{name}_seconds"] = time.perf_counter() - pol_start
            values[name], errors[name] = float(result.value), float(result.error)
            point[f"{name}_converged"] = result.converged
        point["gpu_seconds"] = time.perf_counter() - start
        weight = point["y"] ** 2 / (1 + (1 - point["y"]) ** 2)
        values["F2"] = values["FT"] + values["FL"]
        values["sigma_theory"] = values["FT"] + (1 - weight) * values["FL"]
        errors["F2"] = math.hypot(errors["FT"], errors["FL"])
        errors["sigma_theory"] = math.hypot(errors["FT"], (1 - weight) * errors["FL"])
        assert all(math.isfinite(value) for value in (*values.values(), *errors.values()))
        point["gpu"], point["gpu_reported_errors"] = values, errors
        point["relative_differences"] = {
            key: (value - point["cpu"][key]) / point["cpu"][key]
            for key, value in values.items()
        }
        save()
        print(json.dumps({k: v for k, v in point.items() if k != "sectors"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
