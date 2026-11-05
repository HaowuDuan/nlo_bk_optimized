"""Local build and Python boundary for the custom CUDA NLO BK producer."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from nlo_torch.bk.config import BKConfig, RunningCouplingNLO
from nlo_torch.custom_kernels.extension import load_cuda_extension
from nlo_torch.numerics.interpolation import LogLogSpline


def _load_bk_extension():
    return load_cuda_extension(
        "nlo_torch_bk_nlo_cuda",
        Path(__file__).with_name("kernel.cu"),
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
    """Return histogram weights and double-precision Vegas moments.

    The extension launches a compile-time-specialized CUDA kernel for the
    selected running-coupling distance.  Integrand evaluation remains mixed
    precision, while every statistical reduction is float64.
    """

    if (
        config.RC_NLO
        not in {
            RunningCouplingNLO.PARENT_NLO,
            RunningCouplingNLO.SMALLEST_NLO,
        }
        or config.NF > 3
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
    from nlo_torch.custom_kernels.bk.active_nf import configure_active_nf

    extension = configure_active_nf(_load_bk_extension(), config)
    outputs = extension.bk_nlo_mixed_vegas_summaries(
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


def bk_nlo_shared_estimates64_cuda(
    parents: torch.Tensor,
    unit_points: torch.Tensor,
    edges: torch.Tensor,
    sensitive_interpolator: LogLogSpline,
    r_grid: torch.Tensor,
    config: BKConfig,
    *,
    window: tuple[float, float] = (-9.0, 9.0),
    two_centres: bool = True,
    all_placements: bool = False,
    s_from_n: bool = False,
    return_sample_weights: bool = False,
    fixed_alpha: float = 0.0,
) -> tuple[torch.Tensor, ...]:
    """Float64 K2+Kf estimates for all ``parents`` from one shared point set.

    ``unit_points`` is ``[n, 4]`` in ``[0, 1)``; ``edges`` is the ``[4, 33]``
    importance grid in parent-relative coordinates ``(ln rho1, ln rho2, phi1,
    phi2)`` with ``ln rho - ln r`` in ``window``. Returns ``[parents, 3]``
    estimates (total, K2, Kf) and optionally per-sample absolute weights.
    With ``s_from_n`` the interpolator is the log-log spline of N and the
    kernel uses S = 1 - N; otherwise it is the log-log spline of S.
    ``fixed_alpha`` > 0 replaces the running coupling in K2+Kf by that constant.
    """

    if (
        config.RC_NLO
        not in {
            RunningCouplingNLO.PARENT_NLO,
            RunningCouplingNLO.SMALLEST_NLO,
        }
        or config.NF > 3
    ):
        raise ValueError("the shared K2+Kf estimator requires parent or smallest coupling, NF <= 3")
    from nlo_torch.custom_kernels.bk.active_nf import configure_active_nf

    spline = sensitive_interpolator._spline
    spline_r_grid = getattr(sensitive_interpolator, "_r_grid", None)
    if spline_r_grid is None:
        spline_r_grid = r_grid.double()
    extension = configure_active_nf(_load_bk_extension(), config)
    return tuple(
        extension.bk_nlo_shared_estimates64(
            parents.double().contiguous(),
            unit_points.double().contiguous(),
            edges.double().contiguous(),
            spline_r_grid.double().contiguous(),
            spline.x.double().contiguous(),
            spline.a.double().contiguous(),
            spline.b.double().contiguous(),
            spline.c.double().contiguous(),
            spline.d.double().contiguous(),
            float(window[0]),
            float(window[1] - window[0]),
            two_centres,
            all_placements,
            s_from_n,
            return_sample_weights,
            config.RC_NLO is RunningCouplingNLO.PARENT_NLO,
            *_bk_physics_arguments(config),
            float(fixed_alpha),
        )
    )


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
]
