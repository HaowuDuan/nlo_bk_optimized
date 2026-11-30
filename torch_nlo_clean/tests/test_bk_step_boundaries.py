"""A rounded output boundary must not collapse the next adaptive step."""

from types import SimpleNamespace

import pytest
import torch

from nlo_torch.bk import evolution
from nlo_torch.bk.config import BKConfig


def _problem(monkeypatch):
    calls, epochs = [], []

    def derivative(N, r, rapidity, *args, **kwargs):
        calls.append(float(rapidity))
        return torch.full_like(N, 0.001)

    monkeypatch.setattr(evolution, "_evolve_derivative", derivative)
    r = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    N = torch.zeros_like(r)
    arguments = (r, r.new_tensor([0]), N[None, :], BKConfig(), 52)
    state = SimpleNamespace(set_epoch=epochs.append)
    return N, arguments, state, calls, epochs


@pytest.mark.parametrize("integer", range(3, 9))
def test_output_ulp_above_integer_does_not_generate_tiny_recovery_steps(monkeypatch, integer):
    N, arguments, state, calls, epochs = _problem(monkeypatch)
    target = integer + 2 * torch.finfo(torch.float64).eps * integer
    N, y, h = evolution._adaptive_rk2_to(
        N, target - 0.2, target, 1.0, *arguments, shared_state=state
    )
    assert y == target
    assert len(calls) == 5
    assert h > 0.1
    calls.clear()
    N, y, h = evolution._adaptive_rk2_to(
        N, y, target + 0.2, h, *arguments, shared_state=state
    )
    assert len(calls) == 5
    torch.testing.assert_close(N, torch.full_like(N, 0.0004), rtol=1e-13, atol=0)


def test_real_epoch_boundary_still_splits_a_step(monkeypatch):
    N, arguments, state, calls, epochs = _problem(monkeypatch)
    N, y, h = evolution._adaptive_rk2_to(
        N, 0.8, 1.2, 1.0, *arguments, shared_state=state
    )
    assert y == 1.2
    assert epochs == [0.8, 1.0]
    assert len(calls) == 10
    torch.testing.assert_close(N, torch.full_like(N, 0.0004), rtol=1e-14, atol=0)


def test_a_requested_small_interval_is_integrated(monkeypatch):
    N, arguments, state, calls, epochs = _problem(monkeypatch)
    N, y, h = evolution._adaptive_rk2_to(
        N, 0, 1e-16, 1.0, *arguments, shared_state=state
    )
    assert y == 1e-16
    assert len(calls) == 5
    torch.testing.assert_close(N, torch.full_like(N, 1e-19), rtol=1e-14, atol=0)
