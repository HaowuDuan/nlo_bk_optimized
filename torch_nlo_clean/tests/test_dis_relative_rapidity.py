"""Relative rapidities, initial freezing, phase-space preservation and CUDA parity."""

import math
from dataclasses import replace

import pytest
import torch

from nlo_torch.dipole.amplitude import GBW, BKDipole
from nlo_torch.dipole.table import DipoleTable
from nlo_torch.dis.config import (
    DISConfig,
    HeavyQuarkX,
    Polarization,
    Quark,
    QuarkType,
    RunningCouplingIRScheme,
)
from nlo_torch.dis.lo import integrand_photon_target_LO
from nlo_torch.dis.observables import (
    evolution_rapidity_dipole,
    evolution_rapidity_qqg,
    integrand_dip_massive,
    integrand_qg_nested_massive,
    integrand_qgunsub_massive,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


def _table(*, x0=0.01, device="cpu", dtype=torch.float64, flat=False):
    r = torch.logspace(-5, math.log10(30), 65, device=device, dtype=dtype)
    y = r.new_tensor([0, 1, 2, 4, 8, 10])
    N = (0.1 + (0 if flat else 0.01) * y)[:, None].expand(-1, len(r)).clone()
    return DipoleTable(r, y, N, x0)


def test_bk_queries_use_the_stored_relative_rapidity_and_freeze_below_zero():
    dipole = BKDipole(_table())
    assert dipole.X0() == 0.01
    assert dipole.min_Y == 0 and dipole.max_Y == 10
    r = dipole.table.r[20].expand(3)
    actual = dipole.dipole_amplitude(r, r.new_tensor([-3, 0, 2]))
    torch.testing.assert_close(actual, r.new_tensor([0.1, 0.1, 0.12]))
    dipole.initialize_interpolation(-3)
    torch.testing.assert_close(dipole.dipole_amplitude(r[0], r.new_tensor(-3)), r.new_tensor(0.1))


def test_initial_cache_does_not_freeze_a_small_positive_rapidity():
    dipole = BKDipole(_table())
    dipole.initialize_interpolation(0)
    r = dipole.table.r[20]
    torch.testing.assert_close(
        dipole.dipole_amplitude(r, r.new_tensor(0.0005)), r.new_tensor(0.100005)
    )


def test_upper_relative_endpoint_accepts_roundoff_but_rejects_extrapolation():
    table = _table()
    table.y[-1] = 9.999999999999996
    dipole = BKDipole(table)
    r = table.r[20]
    torch.testing.assert_close(dipole.dipole_amplitude(r, r.new_tensor(10)), r.new_tensor(0.2))
    dipole.initialize_interpolation(10)
    with pytest.raises(ValueError, match="maximum"):
        dipole.initialize_interpolation(10.001)
    with pytest.raises(ValueError, match="Y must lie"):
        dipole.dipole_amplitude(r, r.new_tensor(10.001))


@pytest.mark.parametrize("scheme", tuple(HeavyQuarkX))
def test_dipole_rapidity_includes_the_reference_x0(scheme):
    x, Q2 = torch.tensor(1e-4, dtype=torch.float64), torch.tensor(9.0, dtype=torch.float64)
    X = float(x) * (1 + 4 * 1.4**2 / float(Q2) if scheme is HeavyQuarkX.MassDependentX else 1)
    actual = evolution_rapidity_dipole(x, Q2, 1.4, scheme, x0=0.01)
    assert float(actual) == pytest.approx(math.log(0.01 / X), abs=1e-14)


def test_gbw_scale_is_defined_at_x0_and_uses_relative_evolution():
    dipole = GBW(Qs0sqr=0.2, lambda_=0.3, x0=0.01)
    r = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64)
    y = r.new_tensor([-2, 0, math.log(10)])
    expected = -torch.expm1(-r.square() * 0.2 * torch.exp(0.3 * y.clamp_min(0)) / 4)
    torch.testing.assert_close(dipole.dipole_amplitude(r, y), expected)


def test_lo_x_dependence_matches_relative_table_interpolation():
    dipole = BKDipole(_table())
    r = torch.tensor(0.5, dtype=torch.float64)
    args = (r, r.new_tensor(0.4))
    tail = (r.new_tensor(4), Polarization.L, (Quark(QuarkType.LIGHT, 0.005),), dipole)
    initial = integrand_photon_target_LO(*args, r.new_tensor(0.01), *tail)
    evolved = integrand_photon_target_LO(*args, r.new_tensor(0.001), *tail)
    torch.testing.assert_close(evolved / initial, r.new_tensor((0.1 + 0.01 * math.log(10)) / 0.1))


def test_negative_relative_qqg_rapidity_preserves_its_kinematic_phase_space():
    samples = torch.tensor([[0.2, 0.001, 0.01, 0.015, 0.4]], dtype=torch.float64)
    Q2, x = samples.new_tensor(1), samples.new_tensor(0.001)
    config = DISConfig(cuda_fusion=False)
    quark = Quark(QuarkType.LIGHT, 0.005)
    results = []
    for x0 in (1.0, 0.01):
        results.append(
            integrand_qgunsub_massive(
                samples,
                Q2,
                x,
                Polarization.L,
                quark,
                "I1",
                BKDipole(_table(x0=x0, flat=True)),
                config,
            )
        )
    z2min = x / Q2
    z1 = (1 - z2min) * samples[:, 0]
    z2 = (1 - z1 - z2min) * samples[:, 1] + z2min
    assert float(evolution_rapidity_qqg(x, Q2, z2, x0=0.01)) < 0
    assert float(results[0].abs().max()) > 1e-20
    torch.testing.assert_close(results[1], results[0], rtol=1e-12, atol=0)


def _gpu_inputs():
    samples = torch.quasirandom.SobolEngine(7, scramble=True, seed=18).draw(32).cuda()
    samples = samples.clamp(1e-4, 0.99)
    samples[:4, 1] = samples.new_tensor([0, 1e-6, 1e-4, 0.001])
    return samples, samples.new_tensor(9), samples.new_tensor(0.001)


@CUDA
@pytest.mark.parametrize("pol", (Polarization.L, Polarization.T))
@pytest.mark.parametrize("kind", ("bk", "gbw"))
@pytest.mark.parametrize("scheme", tuple(HeavyQuarkX))
@pytest.mark.parametrize("ir_scheme", tuple(RunningCouplingIRScheme))
def test_cuda_dipole_terms_match_portable_relative_queries(pol, kind, scheme, ir_scheme):
    samples, Q2, x = _gpu_inputs()
    dipole = (
        BKDipole(_table(device="cuda", dtype=torch.float32))
        if kind == "bk"
        else GBW(Qs0sqr=0.2, x0=0.01)
    )
    quark = Quark(QuarkType.C, 1.4)
    config = DISConfig(maxr=2, heavy_quark_x_scheme=scheme, rc_ir_scheme=ir_scheme)
    terms = ("Omega_L_const", "ab", "cd") if pol is Polarization.L else ("T0", "T1", "T2")
    for term, dimensions in zip(terms, (2, 3, 4), strict=True):
        actual = integrand_dip_massive(
            samples[:, :dimensions], Q2, x, pol, quark, term, dipole, config
        )
        expected = integrand_dip_massive(
            samples[:, :dimensions],
            Q2,
            x,
            pol,
            quark,
            term,
            dipole,
            replace(config, cuda_fusion=False),
        )
        scale = max(float(expected.abs().max()), 1e-20)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=scale * 2e-6)


@CUDA
@pytest.mark.parametrize("pol", (Polarization.L, Polarization.T))
@pytest.mark.parametrize("ir_scheme", tuple(RunningCouplingIRScheme))
def test_cuda_gbw_i1_matches_portable_relative_rapidity(pol, ir_scheme):
    from nlo_torch.custom_kernels.dis.i1.extension import dis_gbw_i1_integrand_regions_cuda

    samples, Q2, x = _gpu_inputs()
    config = DISConfig(maxr=2, cuda_fusion=False, rc_ir_scheme=ir_scheme)
    quark = Quark(QuarkType.C, 1.4)
    dipole = GBW(Qs0sqr=0.2, x0=0.01)
    parts = dis_gbw_i1_integrand_regions_cuda(
        Q2,
        x,
        quark.mass,
        samples[:, :5],
        transverse=pol is Polarization.T,
        maxr=2,
        Qs0sqr=0.2,
        lambda_=0.3,
        gamma=1,
        x0=0.01,
        finite_nc=True,
        parent_coupling=False,
        smooth_coupling=ir_scheme is RunningCouplingIRScheme.SMOOTH,
        coupling_C2=1,
        active_flavors=config.active_flavors,
        maximum_alpha=0.7,
    )
    actual = parts[0].double() + parts[1].double()
    expected = integrand_qgunsub_massive(samples[:, :5], Q2, x, pol, quark, "I1", dipole, config)
    scale = max(float(expected.abs().max()), 1e-20)
    torch.testing.assert_close(actual, expected.double(), rtol=3e-3, atol=scale * 2e-5)


@CUDA
@pytest.mark.parametrize("pol", (Polarization.L, Polarization.T))
@pytest.mark.parametrize("term", ("I2", "I3"))
@pytest.mark.parametrize("ir_scheme", tuple(RunningCouplingIRScheme))
def test_nested_gbw_fused_and_portable_outer_factors_use_relative_rapidity(pol, term, ir_scheme):
    samples, Q2, x = _gpu_inputs()
    # Include negative relative rapidities without relying on the cancellation-
    # sensitive z2 -> 0 limit of the nested massive impact factor.
    x = x.new_tensor(0.02)
    samples[:, 1] = 0.05 + 0.6 * samples[:, 1]
    dipole = GBW(Qs0sqr=0.2, x0=0.01)

    class PortableDipole:
        def X0(self):
            return dipole.X0()

        def dipole_amplitude(self, r, y):
            return dipole.dipole_amplitude(r, y)

    config = DISConfig(maxr=2, cuda_nested_points=8, rc_ir_scheme=ir_scheme)
    quark = Quark(QuarkType.C, 1.4)
    actual = integrand_qg_nested_massive(samples[:, :5], Q2, x, pol, quark, term, dipole, config)
    expected = integrand_qg_nested_massive(
        samples[:, :5], Q2, x, pol, quark, term, PortableDipole(), config
    )
    scale = max(float(expected.abs().max()), 1e-20)
    torch.testing.assert_close(actual, expected, rtol=3e-3, atol=scale * 2e-5)
