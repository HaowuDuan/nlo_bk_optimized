"""Exact domain maps and covariance-aware errors for accurate DIS."""

import math

import numpy as np
import pytest
import torch

from nlo_torch.dis.accurate import _map_qg_samples, _replicate_result, map_dipole_samples
from nlo_torch.dis.config import DISConfig


def test_accurate_profile_refines_inner_quadrature_without_overriding_explicit_order():
    assert DISConfig().cuda_nested_points == 48
    assert DISConfig(cuda_accurate=True).cuda_nested_points == 128
    assert DISConfig(cuda_accurate=True, cuda_nested_points=96).cuda_nested_points == 96


@pytest.mark.parametrize("q2,mass", [(2.0, 0.005), (45.0, 1.4)])
def test_dipole_mapping_preserves_an_analytic_unit_cube_integral(q2, mass):
    nodes, weights = np.polynomial.legendre.leggauss(128)
    t, w = torch.tensor((nodes + 1) / 2), torch.tensor(weights / 2)
    z, r = torch.meshgrid(t, t, indexing="ij")
    x = torch.stack((z.flatten(), r.flatten()), 1)
    mapped, jac = map_dipole_samples(x, x.new_tensor(q2), 50, mass)
    values = (1 + mapped[:, 0] ** 2) * (1 + mapped[:, 1] ** 2)
    integral = (values * jac * (w[:, None] * w[None, :]).flatten()).sum()
    assert float(integral) == pytest.approx((4 / 3) ** 2, abs=2e-13)


def test_qqg_mapping_jacobian_matches_autograd_and_preserves_boundaries():
    u = torch.tensor([[0.2, 0.4, 0.5, 0.3, 0.7]], dtype=torch.float64, requires_grad=True)
    q, xbj = u.new_tensor(32), u.new_tensor(0.0008)
    mapped, jac = _map_qg_samples(u, q, xbj, 50, 1.4)
    matrix = torch.autograd.functional.jacobian(
        lambda a: _map_qg_samples(a, q, xbj, 50, 1.4)[0], u
    ).reshape(5, 5)
    torch.testing.assert_close(matrix.det(), jac[0])
    corners = torch.tensor([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float64)
    actual, _ = _map_qg_samples(corners, q, xbj, 50, 1.4)
    torch.testing.assert_close(actual, corners)


def test_correlated_error_keeps_cancelling_contributions_together():
    estimates = [torch.tensor([v, 1 - v, 2.0], dtype=torch.float64) for v in (1, 9, -5, 3)]
    result = _replicate_result(estimates, 100, 0.001, 52)
    assert float(result.value) == 3 and float(result.error) == 0
    assert result.converged
    assert result.n_eval == 100


def test_replicate_error_uses_independent_scrambles_not_pointwise_variance():
    values = [torch.tensor([v, 0.0, 0.0], dtype=torch.float64) for v in (1, 2, 3, 4)]
    result = _replicate_result(values, 128, 0.001, 8)
    assert float(result.value) == 2.5
    assert float(result.error) == pytest.approx(math.sqrt(5 / 3) / 2)
