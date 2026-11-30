"""Opt-in smooth active flavors, threshold regularity, and coupling dispatch."""

from __future__ import annotations

import math

import pytest
import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.bk.derivatives import _alpha_s as derivative_alpha_s
from nlo_torch.bk.derivatives import _persistent_k1_supported
from nlo_torch.bk_kernels.k1 import _alpha_s as k1_alpha_s
from nlo_torch.coupling import (
    ACTIVE_NF_LOG_R_WIDTH,
    ACTIVE_NF_MASSES,
    ACTIVE_NF_SCALES,
    bk_alpha_s,
)
from nlo_torch.custom_kernels.bk.k1.extension import k1_mixed_fixed_grid_integrals_cuda
from nlo_torch.custom_kernels.bk.k2_kf.extension import (
    _bk_physics_arguments,
    bk_nlo_mixed_vegas_summaries_cuda,
)


@pytest.mark.parametrize("nf", (3, 4, 5))
def test_active_nf_is_an_opt_in_coupling_only(nf) -> None:
    r = torch.logspace(-5, 3, 4096, dtype=torch.float64)
    active = bk_alpha_s(r, NF=nf, active_nf=True)
    torch.testing.assert_close(active, bk_alpha_s(r, NF=3, active_nf=True), rtol=0, atol=0)
    assert not torch.equal(active, bk_alpha_s(r, NF=nf, active_nf=False))
    assert BKConfig().ACTIVE_NF is False
    config = BKConfig(NF=nf, ACTIVE_NF=True)
    assert _bk_physics_arguments(config)[0] == nf


def test_quenched_coupling_does_not_gain_quark_flavors() -> None:
    r = torch.logspace(-5, 3, 128, dtype=torch.float64)
    torch.testing.assert_close(
        bk_alpha_s(r, NF=0, active_nf=True), bk_alpha_s(r, NF=0), rtol=0, atol=0
    )


def test_z_pole_anchor_freezing_and_threshold_matching() -> None:
    lambda0, *lambdas = ACTIVE_NF_SCALES

    def branch(q, nf, lam):
        return 1 / (((33 - 2 * nf) / (12 * math.pi))
                    * math.log(q**2 / lam**2 + lambda0))

    assert branch(91.2, 5, lambdas[2]) == pytest.approx(0.118, rel=2e-15)
    assert branch(0, 3, lambdas[0]) == pytest.approx(0.7, rel=2e-15)
    for index, mass in enumerate((1.4, 4.18)):
        lower, upper = 3 + index, 4 + index
        a = branch(mass, lower, lambdas[index])
        b = branch(mass, upper, lambdas[index + 1])
        assert a == pytest.approx(b, rel=2e-15)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_active_nf_matches_user_formula_with_logistic_branch_weights(dtype) -> None:
    c2 = 5.462656497541706
    r = torch.logspace(-5, 3, 257, dtype=dtype)
    q = 2 * math.sqrt(c2) / r.double()
    # Independent scalar evaluation of the supplied branches and logistic weights.
    expected = []
    lambda0, *lambdas = ACTIVE_NF_SCALES
    for scale in q.tolist():
        branches = [
            1 / (((33 - 2 * nf) / (12 * math.pi))
                 * math.log(scale**2 / lam**2 + lambda0))
            for nf, lam in zip((3, 4, 5), lambdas, strict=True)
        ]
        wc, wb = [1 / (1 + (mass / scale)**4) for mass in (1.4, 4.18)]
        expected.append((1 - wb) * ((1 - wc) * branches[0] + wc * branches[1])
                        + wb * branches[2])
    assert ACTIVE_NF_MASSES == (1.4, 4.18)
    assert ACTIVE_NF_LOG_R_WIDTH == 0.25
    actual = bk_alpha_s(r, NF=4, C2=c2, active_nf=True)
    torch.testing.assert_close(actual.double(), torch.tensor(expected, dtype=torch.float64),
                               rtol=3e-7 if dtype is torch.float32 else 2e-15, atol=0)
    assert bool(((actual > 0) & (actual <= 0.7)).all())


def test_active_nf_uses_its_own_z_pole_scales() -> None:
    r = torch.logspace(-5, 3, 128, dtype=torch.float64)
    torch.testing.assert_close(
        bk_alpha_s(r, NF=4, active_nf=True, LambdaQCD=0.35, NC=4),
        bk_alpha_s(r, NF=4, active_nf=True), rtol=0, atol=0,
    )


@pytest.mark.parametrize("mass", (1.4, 4.18))
def test_active_nf_has_no_threshold_jump_in_value_or_derivatives(mass) -> None:
    c2 = 5.462656497541706
    centre = math.log(2 * math.sqrt(c2) / mass)
    x = torch.tensor([centre - 1e-7, centre, centre + 1e-7],
                     dtype=torch.float64, requires_grad=True)
    alpha = bk_alpha_s(x.exp(), NF=3, C2=c2, active_nf=True)
    first = torch.autograd.grad(alpha.sum(), x, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), x)[0]
    assert bool(torch.isfinite(second).all())
    assert float((alpha[2] - alpha[0]).abs().detach()) < 1e-6
    assert float((first[2] - first[0]).abs().detach()) < 1e-6
    assert float((second[2] - second[0]).abs().detach()) < 1e-6


@pytest.mark.parametrize("nf", (0, 3, 4, 5))
def test_fixed_coupling_takes_precedence(nf) -> None:
    r = torch.logspace(-5, 3, 128, dtype=torch.float64)
    torch.testing.assert_close(
        bk_alpha_s(r, NF=nf, active_nf=True, fixed=True, fixed_alpha_s=0.17),
        torch.full_like(r, 0.17),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("nf", (0, 3, 4, 5))
def test_both_bk_call_sites_use_smooth_active_flavors(nf) -> None:
    config = BKConfig(NF=nf, C2=5.462656497541706, ACTIVE_NF=True)
    r = torch.logspace(-5, 3, 128, dtype=torch.float64)
    expected = bk_alpha_s(r, NF=nf, C2=config.C2, active_nf=True)
    torch.testing.assert_close(derivative_alpha_s(r, config), expected, rtol=0, atol=0)
    torch.testing.assert_close(k1_alpha_s(r, config), expected, rtol=0, atol=0)


@pytest.mark.parametrize("nf", (3, 4, 5))
def test_legacy_float32_kernels_reject_smooth_active_nf(nf) -> None:
    config = BKConfig(NF=nf, ACTIVE_NF=True)
    assert not _persistent_k1_supported(config)
    with pytest.raises(ValueError, match="NF"):
        k1_mixed_fixed_grid_integrals_cuda(None, None, None, None, None, config)
    with pytest.raises(ValueError, match="NF"):
        bk_nlo_mixed_vegas_summaries_cuda(
            None, None, None, None, None, None, None, None, None, None, config
        )
