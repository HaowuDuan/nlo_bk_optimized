"""Local build and Python boundary for the custom CUDA NLO BK producer."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from nlo_torch.bk.config import BKConfig, RunningCouplingNLO
from nlo_torch.coupling import ACTIVE_NF_SCALES
from nlo_torch.custom_kernels.extension import load_cuda_extension
from nlo_torch.numerics.interpolation import LogLogSpline


def _load_bk_extension():
    return load_cuda_extension(
        "nlo_torch_bk_nlo_cuda",
        Path(__file__).with_name("kernel.cu"),
    )


def _load_shared_extension():
    return load_cuda_extension(
        "nlo_torch_bk_shared64_cuda",
        Path(__file__).with_name("shared.cu"),
    )


def prepare_bk_shared64_cuda(
    unit_points: torch.Tensor,
    edges: torch.Tensor,
    config: BKConfig,
    *,
    window: tuple[float, float] = (-14.0, 14.0),
    two_centres: bool = True,
    all_placements: bool = False,
) -> torch.Tensor:
    """Precompute dimensionless geometry and the exact two-centre mixture density."""
    if config.RC_NLO not in {
        RunningCouplingNLO.PARENT_NLO,
        RunningCouplingNLO.SMALLEST_NLO,
    }:
        raise ValueError("shared CUDA BK supports parent/smallest coupling")
    return _load_shared_extension().prepare(
        unit_points,
        edges,
        *window,
        two_centres,
        all_placements,
        config.NF,
        config.NC,
    )


def bk_nlo_shared_estimates64_cuda(
    parents: torch.Tensor,
    r_grid: torch.Tensor,
    interpolator_s: LogLogSpline,
    prepared: torch.Tensor,
    config: BKConfig,
    *,
    return_weights: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shared-sample value/error/K2/Kf vectors and optional training weights.

    All geometry, physics, and reductions are float64. The error is the point-moment
    diagnostic; independent scrambled replicas are needed for QMC error validation.
    """
    if config.RC_NLO not in {
        RunningCouplingNLO.PARENT_NLO,
        RunningCouplingNLO.SMALLEST_NLO,
    }:
        raise ValueError("shared CUDA BK supports parent/smallest coupling")
    spline = interpolator_s._spline
    if r_grid.dtype is not torch.float64 or spline.x.dtype is not torch.float64:
        raise TypeError("shared BK requires splines built from the float64 master state")
    return tuple(
        _load_shared_extension().estimate(
            parents.contiguous(),
            prepared,
            spline.x,
            spline.a,
            spline.b,
            spline.c,
            spline.d,
            config.RC_NLO is RunningCouplingNLO.PARENT_NLO,
            return_weights,
            config.NF,
            config.NC,
            config.SYMMETRIZE_Z_Z2_INTEGRATION,
            (11 * config.NC - 2 * config.NF) / (12 * math.pi),
            config.LambdaQCD**2,
            4 * config.C2,
            10 * math.log(2.5),
            config.ACTIVE_NF and config.NF >= 3,
            *ACTIVE_NF_SCALES,
        )
    )


def bk_nlo_mixed_vegas_summaries_cuda(
    r: torch.Tensor,
    edges: torch.Tensor,
    bounds_lower: torch.Tensor,
    bounds_width: torch.Tensor,
    bin_index: torch.Tensor,
    random: torch.Tensor,
    volume: torch.Tensor,
    interpolator_n: LogLogSpline,
    sensitive_interpolator: LogLogSpline,
    r_grid: torch.Tensor,
    config: BKConfig,
    *,
    sensitive_ratio: float = 1e-2,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return histogram weights and disjoint mixed-precision block moments."""

    if (
        config.RC_NLO
        not in {
            RunningCouplingNLO.PARENT_NLO,
            RunningCouplingNLO.SMALLEST_NLO,
        }
        or config.NF > 3
        or config.ACTIVE_NF
    ):
        raise ValueError(
            "mixed Vegas CUDA fusion requires parent or smallest-distance running with NF <= 3"
        )
    if not 0 < sensitive_ratio < 1:
        raise ValueError("sensitive_ratio must lie between zero and one")
    regular_spline = interpolator_n._spline
    sensitive_spline = sensitive_interpolator._spline
    sensitive_r_grid = getattr(sensitive_interpolator, "_r_grid", None)
    if sensitive_r_grid is None:
        sensitive_r_grid = r_grid.double()
    outputs = _load_bk_extension().bk_nlo_mixed_vegas_summaries(
        r,
        edges,
        bounds_lower,
        bounds_width,
        bin_index,
        random,
        volume,
        r_grid,
        regular_spline.x,
        regular_spline.a,
        regular_spline.b,
        regular_spline.c,
        regular_spline.d,
        sensitive_r_grid,
        sensitive_spline.x,
        sensitive_spline.a,
        sensitive_spline.b,
        sensitive_spline.c,
        sensitive_spline.d,
        sensitive_ratio,
        config.RC_NLO is RunningCouplingNLO.PARENT_NLO,
        *_bk_physics_arguments(config),
    )
    return tuple(outputs)


def _bk_physics_arguments(config: BKConfig) -> tuple:
    return (
        config.NF,
        config.NC,
        config.SYMMETRIZE_Z_Z2_INTEGRATION,
        8 * torch.pi**4,
        (11 * config.NC - 2 * config.NF) / (12 * math.pi),
        config.LambdaQCD**2,
        4 * config.C2,
        10 * math.log(2.5),
    )


__all__ = [
    "bk_nlo_mixed_vegas_summaries_cuda",
    "bk_nlo_shared_estimates64_cuda",
    "prepare_bk_shared64_cuda",
]
