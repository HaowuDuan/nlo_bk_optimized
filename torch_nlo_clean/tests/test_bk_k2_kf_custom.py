from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from nlo_torch.bk.config import BKConfig, RunningCouplingLO, RunningCouplingNLO
from nlo_torch.bk.derivatives import _nlo_integrand, nlo_vegas_bounds
from nlo_torch.bk.initial_conditions import MV
from nlo_torch.custom_kernels.bk.k2_kf import extension
from nlo_torch.custom_kernels.integration_triton import vegas_samples_fused
from nlo_torch.numerics.interpolation import LogLogSpline


def _spline_pair(
    *, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, LogLogSpline, LogLogSpline]:
    r_grid = torch.logspace(-6, 1, 101, dtype=torch.float32, device=device)
    amplitude = MV().dipole_amplitude(r_grid)
    return (
        r_grid,
        LogLogSpline(r_grid, amplitude),
        LogLogSpline(r_grid.double(), 1 - amplitude.double()),
    )


@pytest.mark.parametrize(
    ("scheme", "parent_coupling"),
    [
        (RunningCouplingNLO.PARENT_NLO, True),
        (RunningCouplingNLO.SMALLEST_NLO, False),
    ],
)
def test_python_boundary_selects_specialized_coupling_kernel(
    monkeypatch: pytest.MonkeyPatch,
    scheme: RunningCouplingNLO,
    parent_coupling: bool,
) -> None:
    captured: list[tuple[object, ...]] = []
    expected = tuple(torch.tensor(float(index)) for index in range(7))

    class FakeExtension:
        def bk_nlo_mixed_vegas_summaries(self, *arguments: object) -> tuple[torch.Tensor, ...]:
            captured.append(arguments)
            return expected

    monkeypatch.setattr(extension, "_load_bk_extension", lambda: FakeExtension())
    r_grid, interpolator_n, interpolator_s = _spline_pair()
    samples = 8
    bounds_lower = torch.zeros(4)
    bounds_width = torch.ones(4)
    actual = extension.bk_nlo_mixed_vegas_summaries_cuda(
        r_grid[30],
        torch.linspace(0, 1, 33).expand(4, -1).contiguous(),
        bounds_lower,
        bounds_width,
        torch.zeros((samples, 4), dtype=torch.int64),
        torch.full((samples, 4), 0.5),
        torch.prod(bounds_width),
        interpolator_n,
        interpolator_s,
        r_grid,
        replace(BKConfig(), RC_NLO=scheme),
    )
    assert actual == expected
    assert captured[0][-9] is parent_coupling


def test_python_boundary_rejects_fixed_coupling() -> None:
    r_grid, interpolator_n, interpolator_s = _spline_pair()
    samples = 8
    bounds_width = torch.ones(4)
    with pytest.raises(ValueError, match="parent or smallest-distance"):
        extension.bk_nlo_mixed_vegas_summaries_cuda(
            r_grid[30],
            torch.linspace(0, 1, 33).expand(4, -1).contiguous(),
            torch.zeros(4),
            bounds_width,
            torch.zeros((samples, 4), dtype=torch.int64),
            torch.full((samples, 4), 0.5),
            torch.prod(bounds_width),
            interpolator_n,
            interpolator_s,
            r_grid,
            replace(
                BKConfig(),
                RC_LO=RunningCouplingLO.FIXED_LO,
                RC_NLO=RunningCouplingNLO.FIXED_NLO,
            ),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "scheme",
    [RunningCouplingNLO.PARENT_NLO, RunningCouplingNLO.SMALLEST_NLO],
)
def test_specialized_cuda_summaries_use_float64_moments(
    scheme: RunningCouplingNLO,
) -> None:
    device = torch.device("cuda")
    r_grid, interpolator_n, interpolator_s = _spline_pair(device=device)
    generator = torch.Generator(device=device).manual_seed(137)
    samples = 4096
    bounds = nlo_vegas_bounds(r_grid)
    lower = bounds[:, 0].contiguous()
    width = (bounds[:, 1] - bounds[:, 0]).contiguous()
    outputs = extension.bk_nlo_mixed_vegas_summaries_cuda(
        r_grid[30],
        torch.linspace(0, 1, 33, device=device).expand(4, -1).contiguous(),
        lower,
        width,
        torch.randint(32, (samples, 4), device=device, generator=generator),
        torch.rand((samples, 4), device=device, generator=generator),
        torch.prod(width),
        interpolator_n,
        interpolator_s,
        r_grid,
        replace(BKConfig(), RC_NLO=scheme),
    )
    absolute_weight, *moments = outputs
    assert absolute_weight.dtype is torch.float32
    assert all(moment.dtype is torch.float64 for moment in moments)
    assert bool(torch.isfinite(absolute_weight).all())
    assert all(bool(torch.isfinite(moment)) for moment in moments)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "scheme",
    [RunningCouplingNLO.PARENT_NLO, RunningCouplingNLO.SMALLEST_NLO],
)
def test_specialized_cuda_sensitive_region_matches_direct_formula(
    scheme: RunningCouplingNLO,
) -> None:
    device = torch.device("cuda")
    r_grid, interpolator_n, interpolator_s = _spline_pair(device=device)
    generator = torch.Generator(device=device).manual_seed(911)
    samples = 65_533
    config = replace(BKConfig(), RC_NLO=scheme)
    bounds = nlo_vegas_bounds(r_grid)
    lower = bounds[:, 0].contiguous()
    bounds_width = (bounds[:, 1] - bounds[:, 0]).contiguous()
    volume = torch.prod(bounds_width)
    edges = torch.linspace(0, 1, 33, device=device).expand(4, -1).contiguous()
    bin_index = torch.randint(32, (samples, 4), device=device, generator=generator)
    random = torch.rand((samples, 4), device=device, generator=generator)
    r = r_grid[30]
    outputs = extension.bk_nlo_mixed_vegas_summaries_cuda(
        r,
        edges,
        lower,
        bounds_width,
        bin_index,
        random,
        volume,
        interpolator_n,
        interpolator_s,
        r_grid,
        config,
    )
    _, regular_sum, _, sensitive_sum, sensitive_square, _, _ = outputs
    x, width = vegas_samples_fused(edges, lower, bounds_width, bin_index, random)
    z = x[:, 0].exp()
    z2 = x[:, 1].exp()
    x_square = r.square() + z.square() - 2 * r * z * x[:, 2].cos()
    x2_square = r.square() + z2.square() - 2 * r * z2 * x[:, 3].cos()
    first = x_square.clamp_min(0) * z2.square()
    second = x2_square.clamp_min(0) * z.square()
    sensitive = (first - second).abs() / (first + second).clamp_min(
        torch.finfo(torch.float32).tiny
    ) < 1e-2
    x64 = x.double()
    log_z, log_z2, theta, theta2 = x64.T
    expected = _nlo_integrand(
        r.double(),
        log_z.exp(),
        theta,
        log_z2.exp(),
        theta2,
        interpolator_s,
        r_grid.double(),
        replace(config, CUDA_FUSION=False),
    ) * torch.exp(2 * log_z + 2 * log_z2)
    expected = expected * volume.double() * torch.prod((32 * width).double(), dim=1)
    assert bool(sensitive.any())
    torch.testing.assert_close(
        sensitive_sum, expected[sensitive].sum(), rtol=2e-11, atol=5e-14
    )
    torch.testing.assert_close(
        sensitive_square, expected[sensitive].square().sum(), rtol=2e-11, atol=5e-14
    )
    torch.testing.assert_close(
        regular_sum + sensitive_sum, expected.sum(), rtol=5e-3, atol=5e-11
    )
