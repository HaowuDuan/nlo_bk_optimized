"""DIS coupling values from the actual pinned C++ CPU implementation."""

import json
import math
from pathlib import Path

import pytest
import torch

from nlo_torch.coupling import dis_alpha_s_smooth


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("configured_nf", (3, 4, 5))
def test_active_nf_matches_compiled_cpu_at_and_around_both_thresholds(dtype, configured_nf):
    reference = json.loads((Path(__file__).parent / "data/dis_active_nf_cpu.json").read_text())
    r = torch.tensor(reference["r"], dtype=dtype)
    expected = r.new_tensor(reference["alpha_s"])
    actual = dis_alpha_s_smooth(r, Nf=configured_nf, C2=reference["C2"])
    torch.testing.assert_close(actual, expected, rtol=4e-7 if dtype is torch.float32 else 1e-14,
                               atol=0)


def test_active_nf_has_cpu_z_pole_normalization_and_infrared_limit():
    r = torch.tensor([2 / 91.2, float("inf")], dtype=torch.float64)
    torch.testing.assert_close(
        dis_alpha_s_smooth(r, Nf=4), r.new_tensor([0.118, 0.7]), rtol=1e-14, atol=0
    )


@pytest.mark.parametrize("nf", (0, 1, 2))
def test_nf_below_three_keeps_the_cpu_legacy_smooth_formula(nf):
    r = torch.tensor([0.1, 2.0, 20.0], dtype=torch.float64)
    beta0 = (33 - 2 * nf) / (12 * math.pi)
    expected = r.new_tensor([
        1 / (beta0 * math.log((2.5**10 + (4 / (value**2 * 0.241**2))**5)**0.2))
        for value in r.tolist()
    ])
    torch.testing.assert_close(dis_alpha_s_smooth(r, Nf=nf), expected, rtol=1e-14, atol=0)
