"""Full NLO BK evolution (K1 + K2 + Kf) to Y=0.2 (or maxY) with all fixes, for comparison with the original code.

Fixes: same shared sample points for every r point (K2+Kf), every r point evolved (no N>0.99999 freeze),
N kept in float64, r grid extended to r_max=1000 (same points per decade as 500 points on [1e-5, 100]).
Same three-stage step as production (_fixed_rk23_step). C2=5.6124, active n_f.
Writes results/full_evolution_fixed/<path>.npz with r, Y, N (input of tools/momentum.py --rmax 1000).

  python benchmarks/full_evolution_fixed.py smallest|parent [maxY] [all|k1|k1k2|k1kf] [window] [fixed alpha for K2+Kf, 0=running] [KSUB]
The last argument keeps only part of the equation (to isolate where a feature comes from).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k2_spline_test import train_grid, unit_points  # noqa: E402

from nlo_torch.bk import evolution as ev  # noqa: E402
from nlo_torch.bk.config import BKConfig, ResummationCoupling, RunningCouplingLO, RunningCouplingNLO  # noqa: E402
from nlo_torch.bk.initial_conditions import ICDataFile  # noqa: E402
from nlo_torch.custom_kernels.bk.k1.extension import k1_mixed_fixed_grid_integrals_cuda  # noqa: E402
from nlo_torch.custom_kernels.bk.k2_kf.extension import bk_nlo_shared_estimates64_cuda  # noqa: E402
from nlo_torch.numerics.interpolation import LogLogSpline  # noqa: E402

ROOT = Path(__file__).resolve().parent
IC = ROOT / "results/fourier_500/p3_smooth_v3_initial.dat"
OUT = ROOT / "results/full_evolution_fixed"
MAXR = 1000.0
POINTS = 100_000
WINDOW = 9.0  # daughter sizes ln(z/r) in [-WINDOW, WINDOW]; set by the optional 4th argument
FIXED_ALPHA = 0.0  # > 0: frozen coupling in K2+Kf only (K1 keeps its running coupling); optional 5th argument
KSUB = 0.65  # single-log resummation constant in K1; optional 6th argument


def main(path, maxy=0.2, parts="all"):
    rpoints = int(round(499 * math.log(MAXR / 1e-5) / math.log(1e7)))
    cfg = BKConfig(RPOINTS=rpoints, MINR=1e-5, MAXR=MAXR, NF=3, C2=5.6124346544486166, ACTIVE_NF=True, KSUB=KSUB,
                   DE_SOLVER_STEP=0.2, RC_LO=RunningCouplingLO.BALITSKY_LO,
                   RESUM_RC=ResummationCoupling.RESUM_RC_SMALLEST,
                   RC_NLO=RunningCouplingNLO.SMALLEST_NLO if path == "smallest" else RunningCouplingNLO.PARENT_NLO)
    cfg = ev._production_config(cfg, "cuda", torch.float32)
    r32 = ev._r_grid(cfg, device="cuda", dtype=torch.float32); r64 = r32.double()
    act = torch.arange(1, r32.numel(), device="cuda"); parents = r64[act]
    points = unit_points(POINTS, 11)
    N0 = ICDataFile(IC, x0=0.01, device="cuda", dtype=torch.float64).dipole_amplitude(r64)
    edges = train_grid(parents[::8], LogLogSpline(r64, (1 - N0).clamp(0, 1)), r32, cfg, window=(-WINDOW, WINDOW))

    def derivative(N):
        nonlocal edges
        Nc = N.clamp(0, 1)
        spline_N = LogLogSpline(r64, Nc); spline_S = LogLogSpline(r64, (1 - Nc).clamp(0, 1))
        iN = ev._mixed_evolution_interpolators(Nc.float(), r32, cfg)[0]  # float32 copy, only type-checked by K1
        dN = torch.zeros_like(N)
        dN[act] = k1_mixed_fixed_grid_integrals_cuda(r32[act], act, iN, spline_N, r32, cfg).double()
        if parts != "k1":
            column = {"all": 0, "k1k2": 1, "k1kf": 2}[parts]  # 0: K2+Kf, 1: K2 only, 2: Kf only
            dN[act] += bk_nlo_shared_estimates64_cuda(parents, points, edges, spline_S, r32, cfg,
                                                     window=(-WINDOW, WINDOW), fixed_alpha=FIXED_ALPHA)[0][:, column]
        return dN

    t = time.time(); h = cfg.DE_SOLVER_STEP; N = N0
    steps = int(round(maxy / h)); per_unit = int(round(1 / h))
    Ys, Ns = [0.0], [N0.clone()]
    for step in range(1, steps + 1):
        k1 = derivative(N); k2 = derivative(N + 0.5 * h * k1); k3 = derivative(N + h * (-k1 + 2 * k2))
        N = (N + h * (k1 + 4 * k2 + k3) / 6).clamp(0, 1)
        Ys.append(step * h); Ns.append(N.clone())
        if step % per_unit == 0 and step < steps:  # saturation region moves: retrain the shared sampling grid
            edges = train_grid(parents[::8], LogLogSpline(r64, (1 - N).clamp(0, 1)), r32, cfg,
                               window=(-WINDOW, WINDOW))
            print(f"{path}: Y={step * h:.1f} done, {time.time() - t:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = (("" if maxy == 0.2 else f"_y{maxy:g}") + ("" if parts == "all" else f"_{parts}")
           + ("" if WINDOW == 9.0 else f"_w{WINDOW:g}") + ("" if FIXED_ALPHA == 0 else f"_fixed{FIXED_ALPHA:g}") + ("" if KSUB == 0.65 else f"_ksub{KSUB:g}"))
    np.savez(OUT / f"{path}{tag}.npz", r=r64.cpu().numpy(), Y=np.array(Ys),
             N=torch.stack(Ns).cpu().numpy())
    print(f"{path}: {time.time() - t:.1f}s, {r32.numel()} r points", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 4:
        WINDOW = float(sys.argv[4])
    if len(sys.argv) > 5:
        FIXED_ALPHA = float(sys.argv[5])
    if len(sys.argv) > 6:
        KSUB = float(sys.argv[6])
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.2, sys.argv[3] if len(sys.argv) > 3 else "all")
