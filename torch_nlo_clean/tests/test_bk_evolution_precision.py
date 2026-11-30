"""Master-state precision, saturated-parent evolution, and fitted-scale safeguards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nlo_torch.bk import evolution
from nlo_torch.bk.config import BKConfig, IntegrationMethod
from nlo_torch.bk.initial_conditions import ICDataFile
from nlo_torch.cli import nlobk
from nlo_torch.dipole.table import DipoleTable
from nlo_torch.numerics.integration import IntegralResult
from nlo_torch.numerics.interpolation import LogLogSpline


class SaturatedInitial:
    x0 = 0.01

    def dipole_amplitude(self, r):
        return torch.full_like(r, 1 - 2e-8)


def test_explicit_reference_backend_choices_are_preserved():
    config = BKConfig(CUDA_FUSION=False, K1_FIXED=False, K1_FIXED_REFINE=True)
    assert evolution._production_config(config, "cuda", torch.float32) is config


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("euler", (False, True))
def test_float64_master_survives_initialization_history_and_steps(
    monkeypatch, device, euler
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    observed = []

    def derivative(N, r, rapidity, history_y, history_N, *args, **kwargs):
        observed.append((N.dtype, r.dtype, rapidity.dtype, history_y.dtype, history_N.dtype))
        return torch.full_like(N, -1e-8)

    monkeypatch.setattr(evolution, "_evolve_derivative", derivative)
    result = evolution.solve_bk(
        SaturatedInitial(),
        0.4,
        BKConfig(RPOINTS=3, EULER_METHOD=euler, DE_SOLVER_STEP=0.2),
        device=device,
        dtype=torch.float32,
    )
    assert len(observed) == (2 if euler else 10)
    assert all(dtype is torch.float64 for call in observed for dtype in call)
    assert result.N.dtype is torch.float64
    torch.testing.assert_close(
        1 - result.N[-1],
        torch.full_like(result.N[-1], 2.4e-8),
        rtol=0,
        atol=3e-16,
    )


def _write_initial(path):
    grid = torch.logspace(0, 1, 10, dtype=torch.float64)
    path.write_text("".join(f"{float(r):.17g} {1 - 2e-8:.17g}\n" for r in grid))


def test_float32_file_object_is_reloaded_before_master_interpolation(tmp_path) -> None:
    path = tmp_path / "initial.dat"
    _write_initial(path)
    initial = ICDataFile(path, dtype=torch.float32)
    assert bool((initial.N == 1).all())
    result = evolution.solve_bk(
        initial,
        0,
        BKConfig(MINR=1, MAXR=10, RPOINTS=9),
        device="cpu",
        dtype=torch.float32,
    )
    assert result.y.tolist() == [0]
    assert result.N.dtype is torch.float64
    torch.testing.assert_close(
        1 - result.N[0],
        torch.full_like(result.N[0], 2e-8),
        rtol=0,
        atol=3e-16,
    )


def test_portable_derivatives_include_saturated_parents(monkeypatch) -> None:
    lo_parents, nlo_parents = [], []

    def estimate(parent, calls):
        calls.append(float(parent))
        return IntegralResult(parent.new_tensor(0.1), parent.new_tensor(0.0), 2, True, 7)

    monkeypatch.setattr(
        evolution,
        "rapidity_derivative_lo",
        lambda r, *args, **kwargs: estimate(r, lo_parents),
    )
    monkeypatch.setattr(
        evolution,
        "rapidity_derivative_nlo",
        lambda r, *args, **kwargs: estimate(r, nlo_parents),
    )
    r = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    N = r.new_tensor([0.1, 0.9999999, 1.0])
    K1, K2_Kf = evolution._derivative_components(
        r.new_tensor(0),
        N,
        r,
        r.new_tensor([0]),
        N.unsqueeze(0),
        BKConfig(INTMETHOD_NLO=IntegrationMethod.VEGAS),
        seed=7,
    )
    assert lo_parents == nlo_parents == [2.0, 4.0]
    torch.testing.assert_close(K1, r.new_tensor([0, 0.1, 0.1]))
    torch.testing.assert_close(K2_Kf, r.new_tensor([0, 0.1, 0.1]))


def test_batched_k1_includes_all_nonboundary_parents(monkeypatch) -> None:
    calls = []

    def estimate(parents, *args, **kwargs):
        calls.append(parents.clone())
        return SimpleNamespace(value=torch.ones_like(parents))

    monkeypatch.setattr(evolution, "rapidity_derivative_lo_batch", estimate)
    r = torch.tensor([1.0, 2.0, 4.0])
    N = torch.tensor([0.1, 0.9999999, 1.0])
    values, indices = evolution._batched_k1_component(
        N,
        r,
        LogLogSpline(r, N),
        BKConfig(RPOINTS=2),
    )
    assert indices.tolist() == [1, 2]
    torch.testing.assert_close(calls[0], r[1:])
    torch.testing.assert_close(values, r.new_tensor([0, 1, 1]))


def test_dndy_reports_saturated_parents(monkeypatch) -> None:
    monkeypatch.setattr(
        evolution,
        "_derivative_components",
        lambda y, N, *args, **kwargs: (torch.ones_like(N), torch.ones_like(N)),
    )
    result = evolution.compute_dndy(
        SaturatedInitial(),
        BKConfig(RPOINTS=3),
        device="cpu",
        dtype=torch.float32,
    )
    assert result.r.numel() == 3
    assert bool((result.N > 0.99999).all())
    assert result.N.dtype is torch.float64


def test_file_initial_condition_cli_requires_explicit_c2(capsys) -> None:
    with pytest.raises(SystemExit) as error:
        nlobk.main(["--ic-data", "not-opened.dat", "--device", "cpu"])
    assert error.value.code == 2
    assert "--C2 is required with --ic-data" in capsys.readouterr().err


@pytest.mark.parametrize("explicit_intervals", (None, 349))
def test_file_cli_extends_to_1000_and_preserves_log_density(tmp_path, explicit_intervals) -> None:
    initial = tmp_path / "initial.dat"
    grid = torch.logspace(-5, 2, 500, dtype=torch.float64)
    initial.write_text("".join(f"{float(r):.17g} {1 - 2e-8:.17g}\n" for r in grid))
    output = tmp_path / "extended.dat"
    args = [
        "--ic-data",
        str(initial),
        "--C2",
        "5.462656497541706",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--maxy",
        "0",
        "--output",
        str(output),
    ]
    if explicit_intervals is not None:
        args += ["--rpoints", str(explicit_intervals)]
    assert nlobk.main(args) == 0
    from nlo_torch.dipole.table import load_bk_table

    table = load_bk_table(output)
    assert table.r.numel() == (571 if explicit_intervals is None else 350)
    assert float(table.r[0]) == pytest.approx(1e-5)
    assert float(table.r[-1]) == pytest.approx(1000)
    assert float(table.N[0, -1]) == 1
    assert table.N.dtype is torch.float64


@pytest.mark.parametrize("file_input", (False, True))
def test_cli_preserves_explicit_fitted_scale_and_analytic_default(
    monkeypatch, tmp_path, file_input
):
    observed = []

    def solve(initial, maxy, config, **kwargs):
        observed.append((initial, config))
        r = torch.tensor([1.0, 2.0], dtype=torch.float64)
        return DipoleTable(r, r.new_tensor([0]), r.new_tensor([[0.1, 0.2]]), 0.01)

    monkeypatch.setattr(nlobk, "solve_bk", solve)
    args = ["--device", "cpu", "--output", str(tmp_path / "output.dat")]
    if file_input:
        path = tmp_path / "initial.dat"
        _write_initial(path)
        args += ["--ic-data", str(path), "--C2", "5.462656497541706", "--nf", "4", "--active-nf"]
    assert nlobk.main(args) == 0
    assert observed[0][1].C2 == (5.462656497541706 if file_input else 1.0)
    assert observed[0][1].ACTIVE_NF is file_input
    assert observed[0][1].NF == (4 if file_input else 3)
    if file_input:
        assert observed[0][0].N.dtype is torch.float64
