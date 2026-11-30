"""Routing, precision, and streaming regressions for the mixed BK producer."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from nlo_torch.bk.config import BKConfig, IntegrationMethod, RunningCouplingLO, RunningCouplingNLO
from nlo_torch.bk.derivatives import nlo_vegas_bounds, rapidity_derivative_nlo
from nlo_torch.bk.initial_conditions import MV
from nlo_torch.custom_kernels.bk.k2_kf import extension
from nlo_torch.numerics.integration import IntegralResult, VegasState, vegas
from nlo_torch.numerics.interpolation import LogLogSpline

COUPLINGS = (RunningCouplingNLO.PARENT_NLO, RunningCouplingNLO.SMALLEST_NLO)
CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


def _producer_inputs(device: str, samples: int = 257) -> dict:
    r_grid = torch.logspace(-6, math.log10(30), 101, device=device, dtype=torch.float32)
    amplitude = MV().dipole_amplitude(r_grid.double()).float()
    bounds = nlo_vegas_bounds(r_grid)
    generator = torch.Generator(device=device).manual_seed(73)
    labels = torch.randint(32, (samples, 4), device=device, generator=generator)
    random = torch.rand((samples, 4), device=device, generator=generator)
    # Include a finite near-cancellation point so even a short batch exercises
    # the float64 physics branch for both compiled coupling specializations.
    sensitive_point = r_grid.new_tensor([math.log(0.8), math.log(0.81), 1.2, 2 * math.pi - 1.2])
    scaled = 32 * (sensitive_point - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    labels[0] = scaled.floor().long()
    random[0] = scaled - scaled.floor()
    return {
        "r": r_grid.new_tensor(0.5),
        "edges": torch.linspace(0, 1, 33, device=device).expand(4, -1).contiguous(),
        "bounds_lower": bounds[:, 0].contiguous(),
        "bounds_width": bounds[:, 1] - bounds[:, 0],
        "bin_index": labels,
        "random": random,
        "volume": (bounds[:, 1] - bounds[:, 0]).prod(),
        "interpolator_n": LogLogSpline(r_grid, amplitude),
        "sensitive_interpolator": LogLogSpline(r_grid.double(), 1 - amplitude.double()),
        "r_grid": r_grid,
    }


@pytest.mark.parametrize("coupling", COUPLINGS)
def test_boundary_passes_coupling_before_physics_arguments(monkeypatch, coupling) -> None:
    calls = []
    expected = tuple(torch.tensor(float(index)) for index in range(7))

    def producer(*args):
        calls.append(args)
        return list(expected)

    monkeypatch.setattr(
        extension,
        "_load_bk_extension",
        lambda: SimpleNamespace(bk_nlo_mixed_vegas_summaries=producer),
    )
    config = BKConfig(RC_NLO=coupling)
    actual = extension.bk_nlo_mixed_vegas_summaries_cuda(
        **_producer_inputs("cpu"),
        config=config,
        sensitive_ratio=0.02,
    )

    assert all(a is b for a, b in zip(actual, expected, strict=True))
    assert len(calls) == 1
    args = calls[0]
    assert len(args) == 29
    assert args[-10] == 0.02
    assert args[-9] is (coupling is RunningCouplingNLO.PARENT_NLO)
    assert args[-8:] == extension._bk_physics_arguments(config)


@pytest.mark.parametrize(
    "config",
    (
        BKConfig(RC_LO=RunningCouplingLO.FIXED_LO, RC_NLO=RunningCouplingNLO.FIXED_NLO),
        BKConfig(RC_NLO=RunningCouplingNLO.PARENT_NLO, NF=5),
        BKConfig(RC_NLO=RunningCouplingNLO.SMALLEST_NLO, NF=5),
    ),
)
def test_boundary_rejects_unvalidated_configurations(monkeypatch, config) -> None:
    monkeypatch.setattr(
        extension,
        "_load_bk_extension",
        lambda: pytest.fail("unsupported CUDA build requested"),
    )
    with pytest.raises(ValueError, match="parent or smallest-distance running with NF <= 3"):
        extension.bk_nlo_mixed_vegas_summaries_cuda(**_producer_inputs("cpu"), config=config)


@pytest.mark.parametrize(
    ("coupling", "nf", "custom"),
    (
        (RunningCouplingNLO.PARENT_NLO, 3, True),
        (RunningCouplingNLO.SMALLEST_NLO, 3, True),
        (RunningCouplingNLO.PARENT_NLO, 5, False),
        (RunningCouplingNLO.SMALLEST_NLO, 5, False),
        (RunningCouplingNLO.FIXED_NLO, 3, False),
    ),
)
def test_dispatch_preserves_fallback_and_configured_vegas_tolerance(
    monkeypatch,
    coupling,
    nf,
    custom,
) -> None:
    captured = {}
    expected = IntegralResult(torch.tensor(1.0), torch.tensor(0.1), 220_000, True, 7)

    def integrate(function, bounds, **kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr("nlo_torch.bk.derivatives.vegas", integrate)
    config = BKConfig(
        RC_NLO=coupling,
        INTMETHOD_NLO=IntegrationMethod.VEGAS,
        NF=nf,
        MCINTACCURACY=0.0375,
        RC_LO=(
            RunningCouplingLO.FIXED_LO
            if coupling is RunningCouplingNLO.FIXED_NLO
            else RunningCouplingLO.BALITSKY_LO
        ),
    )
    inputs = _producer_inputs("cpu")
    result = rapidity_derivative_nlo(
        inputs["r"],
        inputs["sensitive_interpolator"],
        inputs["r_grid"],
        config,
        regular_interpolator_N=inputs["interpolator_n"],
        sensitive_interpolator_S=inputs["sensitive_interpolator"],
        integration_bounds=SimpleNamespace(is_cuda=True, dtype=torch.float32),
    )

    assert result is expected
    assert (captured["cuda_weighted_function"] is not None) is custom
    assert captured["epsrel"] == config.MCINTACCURACY
    assert captured["samples_per_iteration"] == config.MCINTPOINTS
    assert captured["warmup_samples"] == config.MCINTPOINTS // 5
    assert captured["min_iterations"] == 2
    assert captured["max_iterations"] == 4


@CUDA_REQUIRED
@pytest.mark.parametrize("coupling", COUPLINGS)
def test_cuda_specializations_return_finite_float64_moments(coupling) -> None:
    # Identical seeded inputs exercise tail blocks and the maximum 512-block reduction.
    for samples in (257, 65_536):
        inputs = _producer_inputs("cuda", samples)
        outputs = extension.bk_nlo_mixed_vegas_summaries_cuda(
            **inputs,
            config=BKConfig(RC_NLO=coupling),
        )
        assert len(outputs) == 7
        assert outputs[0].shape == (samples,)
        assert outputs[0].dtype is torch.float32
        assert all(moment.ndim == 0 and moment.dtype is torch.float64 for moment in outputs[1:])
        assert all(bool(torch.isfinite(output).all()) for output in outputs)
        assert float(outputs[2]) > 0
        assert float(outputs[4]) > 0


@CUDA_REQUIRED
def test_vegas_streams_float64_moments_without_losing_sensitive_cancellation() -> None:
    samples = 131_074
    large = 2**24
    counts = []
    state = VegasState()

    def summaries(edges, lower, width, labels, random, volume):
        count = random.shape[0]
        counts.append(count)
        # Half the samples are +large in the regular region, half -large+1 in
        # the sensitive region. Casting sensitive sums to float32 loses the +1.
        regular_sum = torch.tensor(count // 2 * large, device="cuda", dtype=torch.float64)
        sensitive_sum = torch.tensor(
            count // 2 * (-large + 1),
            device="cuda",
            dtype=torch.float64,
        )
        return (
            torch.full((count,), float(large), device="cuda"),
            regular_sum,
            regular_sum * large,
            sensitive_sum,
            sensitive_sum * (-large + 1),
            regular_sum + sensitive_sum,
            regular_sum.new_zeros(()),
        )

    result = vegas(
        lambda x: pytest.fail("custom summaries fell through to the reference integrand"),
        torch.tensor([[0.0, 1.0]] * 4, device="cuda"),
        samples_per_iteration=samples,
        min_iterations=1,
        max_iterations=1,
        cuda_mask_fusion=True,
        cuda_weighted_function=summaries,
        state=state,
        seed=17,
    )

    assert counts == [65_536, 65_536, 2]
    assert result.n_eval == samples
    assert result.value.dtype is torch.float64
    assert result.error.dtype is torch.float64
    assert float(result.value) == pytest.approx(0.5, rel=1e-12)
    assert float(result.error) == pytest.approx((large - 0.5) / math.sqrt(samples - 1), rel=1e-12)
    torch.testing.assert_close(state.last_components, result.value.new_tensor([0.5, 0.0]))
