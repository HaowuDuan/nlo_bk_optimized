"""Independent normalization, precision, streaming, and common-point regressions."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from nlo_torch.bk.config import BKConfig, RunningCouplingNLO
from nlo_torch.bk.evolution import _r_grid
from nlo_torch.bk.initial_conditions import MV
from nlo_torch.bk.shared import SharedNLOState, map_shared_points
from nlo_torch.custom_kernels.bk.k1.extension import k1_fixed_integrals64_cuda
from nlo_torch.custom_kernels.bk.k2_kf.extension import bk_nlo_shared_estimates64_cuda
from nlo_torch.numerics.interpolation import LogLogSpline
from nlo_torch.numerics.momentum import fourier_bessel

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


@pytest.mark.parametrize("all_placements", (False, True))
def test_two_centre_mixture_has_correct_four_dimensional_normalization(all_placements):
    points = torch.quasirandom.SobolEngine(6, scramble=True, seed=52).draw(
        32768, dtype=torch.float64
    )
    edges = torch.linspace(0, 1, 33, dtype=torch.float64).expand(4, -1).contiguous()
    positions, weights = map_shared_points(points, edges, (-4, 4), True, all_placements)
    estimate = ((-positions.square().sum(dim=2)).exp() * weights).mean()
    assert float(estimate) == pytest.approx(math.pi**2, rel=0.01)


def _inputs(config):
    grid = _r_grid(config, device="cuda", dtype=torch.float64)
    N = MV().dipole_amplitude(grid)
    return grid, LogLogSpline(grid, 1 - N)


@CUDA
@pytest.mark.parametrize("nf", (0, 3, 4, 5))
@pytest.mark.parametrize("active", (False, True))
@pytest.mark.parametrize(
    "coupling", (RunningCouplingNLO.PARENT_NLO, RunningCouplingNLO.SMALLEST_NLO)
)
def test_shared_cuda_matches_readable_physics_on_identical_points(nf, active, coupling):
    config = BKConfig(
        RPOINTS=100,
        MCINTPOINTS=4096,
        SHARED_TRAIN_ROUNDS=0,
        SHARED_WINDOW=(-2, 2),
        ACTIVE_NF=active,
        NF=nf,
        C2=5.462656497541706,
        RC_NLO=coupling,
    )
    grid, spline = _inputs(config)
    parents = grid.new_tensor([0.1, 0.5, 2.0])
    first, second = SharedNLOState(seed=73), SharedNLOState(seed=73)
    actual = first.estimate(parents, grid, spline, config)
    reference = second.estimate(parents, grid, spline, replace(config, CUDA_FUSION=False))
    torch.testing.assert_close(actual, reference, rtol=2e-7, atol=1e-12)


@CUDA
def test_shared_streaming_exceeds_65536_and_duplicate_parents_use_identical_samples():
    config = BKConfig(RPOINTS=50, MCINTPOINTS=65537, SHARED_TRAIN_ROUNDS=0, NF=4)
    grid, spline = _inputs(config)
    parents = grid.new_tensor([0.5, 0.5])
    state = SharedNLOState(seed=52)
    whole = state.estimate(parents, grid, spline, config)
    assert state.points.shape == (65537, 6)
    assert whole.dtype is torch.float64
    torch.testing.assert_close(whole[0], whole[1], rtol=0, atol=0)
    estimates = []
    for start, end in ((0, 32768), (32768, 65537)):
        prepared = state.prepared[:, start:end, :].contiguous()
        estimates.append(
            bk_nlo_shared_estimates64_cuda(parents, grid, spline, prepared, config)[0]
            * (end - start)
        )
    torch.testing.assert_close(whole, (estimates[0] + estimates[1]) / 65537, rtol=1e-12, atol=1e-18)


@CUDA
def test_active_flavors_change_alpha_only_and_preserve_kernel_nf():
    config = BKConfig(MCINTPOINTS=4096, SHARED_TRAIN_ROUNDS=0, ACTIVE_NF=True)
    grid, spline = _inputs(config)
    parents = grid.new_tensor([0.1, 0.5, 2.0])
    components = []
    for nf in (3, 4, 5):
        state = SharedNLOState(seed=52)
        state.estimate(parents, grid, spline, replace(config, NF=nf))
        components.append(state.last_components)
    for nf, actual in zip((4, 5), components[1:], strict=True):
        torch.testing.assert_close(actual[:, 0], components[0][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(actual[:, 1], components[0][:, 1] * nf / 3,
                                   rtol=1e-12, atol=1e-15)


def test_importance_training_changes_only_at_accepted_integer_epochs(monkeypatch):
    config = BKConfig(MCINTPOINTS=32, SHARED_TRAIN_POINTS=32, SHARED_TRAIN_ROUNDS=1)
    state = SharedNLOState(seed=52)
    parents = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    monkeypatch.setattr(state, "_prepare", lambda *args: None)

    def evaluate(p, g, s, prepared, c, return_weights=False):
        weights = p.new_ones((len(p), c.SHARED_TRAIN_POINTS))
        return p, p, p, p, weights

    monkeypatch.setattr(state, "_evaluate", evaluate)
    for y in (0, 0.1, 0.2, 0.8, 1, 1.2):
        state.set_epoch(y)
        state.ensure_grid(parents, None, None, config)
    assert state.training_epochs == [0, 1]
    assert state.points.shape == (32, 6)
    with pytest.raises(ValueError, match="settings changed"):
        state.ensure_grid(parents, None, None, replace(config, MCINTPOINTS=64))


def test_shared_requires_at_least_two_points():
    with pytest.raises(ValueError, match="at least two"):
        BKConfig(MCINTPOINTS=1)


@CUDA
@pytest.mark.parametrize("nf", (0, 3, 4, 5))
@pytest.mark.parametrize("active", (False, True))
def test_native_k1_64_matches_independent_tensor_quadrature(nf, active):
    from nlo_torch.bk.derivatives import _lo_integrand

    config = BKConfig(RPOINTS=100, NF=nf, ACTIVE_NF=active, C2=5.462656497541706)
    grid, _ = _inputs(config)
    N = MV().dipole_amplitude(grid)
    spline = LogLogSpline(grid, N)
    # Production parents are spline knots, so the singular corner is a panel boundary.
    parents = grid[torch.searchsorted(grid, grid.new_tensor([0.2, 1.0]))].contiguous()
    # Match quadrature for NF>3 to isolate coupling/physics parity across hard thresholds.
    options = {"radial_order": 24, "angular_order": 96} if nf > 3 and not active else {}
    actual = k1_fixed_integrals64_cuda(parents, spline, grid, config, **options)
    nr, wr = np.polynomial.legendre.leggauss(24)
    nt, wt = np.polynomial.legendre.leggauss(96)
    nr, wr, nt, wt = (grid.new_tensor(v) for v in (nr, wr, nt, wt))
    log = grid.log()
    half = (log[1:] - log[:-1]) / 2
    centre = (log[1:] + log[:-1]) / 2
    z = (centre[:, None] + half[:, None] * nr).exp()
    v = (nt + 1) / 2
    weight = half[:, None, None] * wr[None, :, None] * wt[None, None, :] * math.pi * v
    for index, parent in enumerate(parents):
        value = _lo_integrand(
            parent,
            z[:, :, None],
            math.pi * v * v,
            spline,
            grid,
            replace(config, CUDA_FUSION=False),
            None,
            None,
            None,
        )
        reference = (value * 2 * z[:, :, None].square() * weight).sum()
        torch.testing.assert_close(actual[index], reference, rtol=1e-3, atol=1e-11)


def test_filon_gaussian_normalization_includes_origin():
    r = np.geomspace(0.01, 20, 2001)
    N = -np.expm1(-r * r / 4)
    k = np.array([0.01, 0.1, 1.0, 2.0, 3.0])
    actual = fourier_bessel(r, N, k, panels=1024)
    np.testing.assert_allclose(actual, 4 * np.pi * np.exp(-k * k), rtol=2e-6, atol=1e-8)


def test_fourier_does_not_remove_a_physical_negative_lobe():
    r = np.geomspace(1e-4, 10, 1001)
    N = -np.expm1(-(r**4))
    value = fourier_bessel(r, N, np.array([1.0, 6.0]), panels=1024)
    assert value[0] > 0 and value[1] < 0
