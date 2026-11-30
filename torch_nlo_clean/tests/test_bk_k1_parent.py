"""Native FP64 K1 parent-coupling formula parity and evolution routing."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from nlo_torch.bk import evolution
from nlo_torch.bk.config import (
    BKConfig,
    BKOrder,
    ResummationCoupling,
    RunningCouplingLO,
    RunningCouplingNLO,
)
from nlo_torch.bk.derivatives import _lo_integrand
from nlo_torch.bk.initial_conditions import MV
from nlo_torch.custom_kernels.bk.k1 import extension
from nlo_torch.numerics.interpolation import LogLogSpline

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
LO_CHOICES = (RunningCouplingLO.BALITSKY_LO, RunningCouplingLO.PARENT_LO)
RESUM_CHOICES = (ResummationCoupling.RESUM_RC_SMALLEST, ResummationCoupling.RESUM_RC_PARENT)


def tensor_quadrature(parents, spline, grid, config, *, radial_order=8, angular_order=24):
    """Integrate the original PyTorch physics on exactly the native quadrature nodes."""
    nr, wr = np.polynomial.legendre.leggauss(radial_order)
    nt, wt = np.polynomial.legendre.leggauss(angular_order)
    nr, wr, nt, wt = (grid.new_tensor(v) for v in (nr, wr, nt, wt))
    log = grid.log()
    half = (log[1:] - log[:-1]) / 2
    z = ((log[1:] + log[:-1])[:, None] / 2 + half[:, None] * nr).exp()
    v = (nt + 1) / 2
    weight = half[:, None, None] * wr[None, :, None] * wt * math.pi * v
    reference = replace(config, CUDA_FUSION=False)
    values = []
    for parent in parents:
        integrand = _lo_integrand(parent, z[:, :, None], math.pi * v * v,
                                  spline, grid, reference, None, None, None)
        values.append((integrand * 2 * z[:, :, None].square() * weight).sum())
    return torch.stack(values)


@pytest.mark.parametrize("config", (
    BKConfig(RC_LO=RunningCouplingLO.SMALLEST_LO),
    BKConfig(RC_LO=RunningCouplingLO.FAC_LO),
    BKConfig(RC_LO=RunningCouplingLO.BEUF_LO),
    BKConfig(RC_LO=RunningCouplingLO.FIXED_LO, RC_NLO=RunningCouplingNLO.FIXED_NLO),
    BKConfig(RESUM_RC=ResummationCoupling.RESUM_RC_FIXED),
    BKConfig(Order=BKOrder.NLO),
    BKConfig(KINEMATICAL_CONSTRAINT=True, EULER_METHOD=True),
))
def test_unsupported_native_physics_rejects_before_loading_cuda(monkeypatch, config):
    monkeypatch.setattr(extension, "load_cuda_extension",
                        lambda *a, **k: pytest.fail("unsupported native CUDA build"))
    assert not extension.supports_native_k1_config(config)
    with pytest.raises(ValueError, match="native float64 K1 requires"):
        extension.k1_fixed_integrals64_cuda(None, None, None, config)


@CUDA
@pytest.mark.parametrize("lo", LO_CHOICES)
@pytest.mark.parametrize("resum", RESUM_CHOICES)
@pytest.mark.parametrize("nf", (0, 3, 4, 5))
@pytest.mark.parametrize("active", (False, True))
def test_parent_combinations_match_independent_tensor_quadrature(lo, resum, nf, active):
    config = BKConfig(MINR=1e-5, MAXR=1000, RPOINTS=100, C2=5.249635344067045,
                      NF=nf, ACTIVE_NF=active, RC_LO=lo, RESUM_RC=resum)
    grid = evolution._r_grid(config, device="cuda", dtype=torch.float64)
    spline = LogLogSpline(grid, MV().dipole_amplitude(grid))
    indices = torch.searchsorted(grid, grid.new_tensor([1e-5, .001, .05, .5, 5., 30.]))
    parents = grid[indices].contiguous()
    actual = extension.k1_fixed_integrals64_cuda(parents, spline, grid, config)
    expected = tensor_quadrature(parents, spline, grid, config)
    # Retain the original CUDA I1 polynomial, whose accuracy is below torch's
    # double-precision I1; do not silently change existing evolution results.
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-13)


@CUDA
@pytest.mark.parametrize("lo", LO_CHOICES)
@pytest.mark.parametrize("resum", RESUM_CHOICES)
def test_production_dispatch_uses_native_for_each_supported_combination(monkeypatch, lo, resum):
    config = BKConfig(MINR=1e-4, MAXR=30, RPOINTS=16, MCINTPOINTS=64,
                      SHARED_TRAIN_ROUNDS=0, NF=4, ACTIVE_NF=True, RC_LO=lo,
                      RESUM_RC=resum, RC_NLO=RunningCouplingNLO.PARENT_NLO)
    grid = evolution._r_grid(config, device="cuda", dtype=torch.float64)
    amplitude = MV().dipole_amplitude(grid)
    original = extension.k1_fixed_integrals64_cuda
    calls = []

    def native(*args, **kwargs):
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(extension, "k1_fixed_integrals64_cuda", native)
    monkeypatch.setattr(evolution, "rapidity_derivative_lo",
                        lambda *a, **k: pytest.fail("supported K1 used generic integration"))
    k1, nlo = evolution._derivative_components(
        grid.new_tensor(0), amplitude, grid, grid.new_tensor([0]), amplitude[None, :],
        config, seed=73,
    )
    assert calls == [config]
    assert float(k1[0]) == 0
    expected = original(grid[1:].contiguous(), LogLogSpline(grid, amplitude), grid, config)
    torch.testing.assert_close(k1[1:], expected, rtol=0, atol=0)
    assert bool(torch.isfinite(nlo).all())


@CUDA
def test_all_parent_short_evolution_matches_tensor_k1_reference(monkeypatch):
    config = BKConfig(MINR=.001, MAXR=20, RPOINTS=12, MCINTPOINTS=128,
                      SHARED_TRAIN_ROUNDS=0, NF=4, ACTIVE_NF=True, DE_SOLVER_STEP=.001,
                      RC_LO=RunningCouplingLO.PARENT_LO,
                      RESUM_RC=ResummationCoupling.RESUM_RC_PARENT,
                      RC_NLO=RunningCouplingNLO.PARENT_NLO)
    monkeypatch.setattr(evolution, "rapidity_derivative_lo",
                        lambda *a, **k: pytest.fail("all-parent evolution left the native path"))
    fast = evolution.solve_bk(MV(), .002, config, device="cuda", seed=73)
    monkeypatch.setattr(extension, "k1_fixed_integrals64_cuda", tensor_quadrature)
    reference = evolution.solve_bk(MV(), .002, config, device="cuda", seed=73)
    torch.testing.assert_close(fast.N, reference.N, rtol=2e-10, atol=1e-13)
    torch.testing.assert_close(fast.r, reference.r, rtol=0, atol=0)
    torch.testing.assert_close(fast.y, reference.y, rtol=0, atol=0)


@CUDA
def test_legacy_mixed_k1_keeps_default_double_integrand():
    config = BKConfig(C2=5.249635344067045, NF=3, ACTIVE_NF=False)
    grid32 = evolution._r_grid(config, device="cuda", dtype=torch.float32)
    grid64 = grid32.double()
    N64 = MV().dipole_amplitude(grid64)
    regular = LogLogSpline(grid32, N64.float())
    sensitive = LogLogSpline(grid64, N64)
    indices = torch.tensor([30, 50, 65, 85], device="cuda", dtype=torch.int64)
    parents = grid32[indices].contiguous()
    mixed = extension.k1_mixed_fixed_grid_integrals_cuda(
        parents, indices, regular, sensitive, grid32, config
    )
    native = extension.k1_fixed_integrals64_cuda(parents.double(), sensitive, grid64, config)
    torch.testing.assert_close(mixed.double(), native, rtol=2e-6, atol=1e-12)
