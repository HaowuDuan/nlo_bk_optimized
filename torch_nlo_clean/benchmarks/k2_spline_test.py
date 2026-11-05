"""Goal: decide whether the K2+Kf noise where N -> 1 comes from Monte Carlo error or from the
spline of ln S that K2+Kf uses to read S between the r points.

Setup: p3_smooth_v3 initial condition (float64), C2=5.6124, active n_f, every r point evolved,
one Euler step of Y=0.2 so that only the derivative differs between the variants:
  k1          : K1 only (reference; K1 reads N through the ln N spline)
  lnS_100k    : K1 + K2+Kf, S from the ln S spline, 100k shared sample points
  lnS_1600k   : same, 16x more points          -> if this fixes it: Monte Carlo
  lnN_100k    : K1 + K2+Kf, S = 1 - N from the ln N spline, 100k -> if this fixes it: the ln S spline
Each N(Y=0.2) is written as r, Y, N and transformed with tools/momentum.py.

  python benchmarks/k2_spline_test.py smallest|parent [split]
Optional third argument: r_max (default 100), e.g. "split 1000" to test the edge of the r grid.
With "split": k1, k1_k2 (K1 + K2 only), k1_kf (K1 + Kf only), lnS_100k (K1 + K2 + Kf), to find which part is noisy.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

from nlo_torch.bk import evolution as ev
from nlo_torch.bk.config import BKConfig, ResummationCoupling, RunningCouplingLO, RunningCouplingNLO
from nlo_torch.bk.initial_conditions import ICDataFile
from nlo_torch.custom_kernels.bk.k1.extension import k1_mixed_fixed_grid_integrals_cuda
from nlo_torch.custom_kernels.bk.k2_kf.extension import bk_nlo_shared_estimates64_cuda
from nlo_torch.numerics.interpolation import LogLogSpline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/k2_spline_test"
IC = ROOT / "results/fourier_500/p3_smooth_v3_initial.dat"
BINS = 32


def unit_points(n, seed):
    return torch.quasirandom.SobolEngine(4, scramble=True, seed=seed).draw(n).double().cuda().clamp(0, 1 - 1e-12)


def train_grid(parents, spline, r32, cfg, iterations=5, samples=20_000, window=(-9.0, 9.0)):
    """Shared importance grid from |integrand| histograms pooled over parents (each normalised)."""
    edges = torch.linspace(0, 1, BINS + 1, device="cuda", dtype=torch.float64).expand(4, -1).contiguous()
    for it in range(iterations):
        g = torch.Generator(device="cuda").manual_seed(1000 + it)
        u = torch.rand((samples, 4), device="cuda", generator=g, dtype=torch.float64).clamp(0, 1 - 1e-12)
        _, w = bk_nlo_shared_estimates64_cuda(parents, u, edges, spline, r32, cfg, window=window,
                                              return_sample_weights=True)
        w = w.double(); w = (w / w.sum(1, keepdim=True).clamp_min(1e-300)).sum(0)
        b = torch.floor(u * BINS).long().clamp(0, BINS - 1)
        new = []
        for dim in range(4):
            h = torch.bincount(b[:, dim], weights=w, minlength=BINS)
            sm = h.clone(); sm[1:-1] = (h[:-2] + h[1:-1] + h[2:]) / 3; sm[0] = (h[0] + h[1]) / 2; sm[-1] = (h[-2] + h[-1]) / 2
            sm = sm / sm.sum()
            imp = ((sm - 1) / torch.log(sm.clamp_min(1e-300))).abs() ** 1.5 + 1e-12
            cum = torch.cat([imp.new_zeros(1), torch.cumsum(imp, 0)]); cum = cum / cum[-1]
            t = torch.linspace(0, 1, BINS + 1, dtype=torch.float64, device="cuda")
            i = torch.searchsorted(cum, t, right=True).sub(1).clamp(0, BINS - 1)
            e = edges[dim, i] + (t - cum[i]) / (cum[i + 1] - cum[i]) * (edges[dim, i + 1] - edges[dim, i])
            e[0], e[-1] = 0, 1
            new.append(e)
        edges = torch.stack(new).contiguous()
    return edges


def main(path):
    maxr = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
    rpoints = int(round(499 * math.log(maxr / 1e-5) / math.log(1e7)))  # same points per decade as 500 on [1e-5, 100]
    cfg = BKConfig(RPOINTS=rpoints, MINR=1e-5, MAXR=maxr, NF=3, C2=5.6124346544486166, ACTIVE_NF=True,
                   RC_LO=RunningCouplingLO.BALITSKY_LO, RESUM_RC=ResummationCoupling.RESUM_RC_SMALLEST,
                   RC_NLO=RunningCouplingNLO.SMALLEST_NLO if path == "smallest" else RunningCouplingNLO.PARENT_NLO)
    cfg = ev._production_config(cfg, "cuda", torch.float32)
    r32 = ev._r_grid(cfg, device="cuda", dtype=torch.float32); r64 = r32.double()
    N0 = ICDataFile(IC, x0=0.01, device="cuda", dtype=torch.float64).dipole_amplitude(r64)
    N0 = torch.where(r64 > 100.0, torch.ones_like(N0), N0)  # IC table ends at 100; beyond it N=1, as in the transform
    spline_N = LogLogSpline(r64, N0); spline_S = LogLogSpline(r64, (1 - N0).clamp(0, 1))
    act = torch.arange(1, r32.numel(), device="cuda"); parents = r64[act]

    iN = ev._mixed_evolution_interpolators(N0.float(), r32, cfg)[0]
    K1 = torch.zeros_like(N0)
    K1[act] = k1_mixed_fixed_grid_integrals_cuda(r32[act], act, iN, spline_N, r32, cfg).double()
    edges = train_grid(parents[::8], spline_S, r32, cfg)

    def k2(n, s_from_n, part=0):
        """part 0: K2+Kf, 1: K2 only, 2: Kf only."""
        spline = spline_N if s_from_n else spline_S
        out = torch.zeros_like(N0)
        out[act] = bk_nlo_shared_estimates64_cuda(parents, unit_points(n, 11), edges, spline, r32, cfg, s_from_n=s_from_n)[0][:, part]
        return out

    if len(sys.argv) > 2 and sys.argv[2] == "split":
        derivatives = {"k1": K1, "k1_k2": K1 + k2(100_000, False, 1), "k1_kf": K1 + k2(100_000, False, 2),
                       "lnS_100k": K1 + k2(100_000, False)}
    else:
        derivatives = {"k1": K1, "lnS_100k": K1 + k2(100_000, False), "lnS_1600k": K1 + k2(1_600_000, False),
                       "lnN_100k": K1 + k2(100_000, True)}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, dN in derivatives.items():
        N1 = (N0 + 0.2 * dN).clamp(0, 1)
        tag = "" if maxr == 100.0 else f"_rmax{maxr:g}"
        np.savez(OUT / f"{path}_{name}{tag}.npz", r=r64.cpu().numpy(), Y=np.array([0.0, 0.2]),
                 N=torch.stack((N0, N1)).cpu().numpy())
        print(f"{path}_{name}: saved", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
