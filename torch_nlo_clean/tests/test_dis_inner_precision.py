"""Nested CUDA moments against direct FP64 quadrature, including UV cancellation."""

import json
from pathlib import Path

import pytest
import torch

from nlo_torch.custom_kernels.dis.i2_i3.extension import dis_nested_i2_i3_cuda


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("transverse", (False, True))
def test_barred_moments_preserve_small_mass_shifts(transverse):
    records = json.loads((Path(__file__).parent / "data/dis_inner_fp64.json").read_text())
    q = torch.tensor(32.0, dtype=torch.float32, device="cuda")
    z1 = q.new_tensor([0.2, 0.4, 0.1, 0.5, 0.9, 0.1, 0.01, 0.3])
    z2 = q.new_tensor([0.01, 0.002, 0.1, 0.01, 0.001, 0.001, 0.001, 0.4])
    r1 = q.new_tensor([0.5, 1.0, 0.1, 2.0, 0.1, 1.0, 5.0, 1.0])
    r2 = q.new_tensor([0.25, 0.2, 0.001, 0.7, 0.5, 1.001, 0.1, 2.0])
    phi = q.new_tensor([1.0, 2.0, 0.3, 0.5, 1.0, 0.001, 0.5, 2.0])
    r12 = (r1 - r2).square() + 4 * r1 * r2 * torch.sin(phi / 2).square()
    actual = dis_nested_i2_i3_cuda(
        q, 1.4, z1, z2, r1.square(), r2.square(), r12, transverse=transverse, points=128
    )
    reference = [v for v in records if v["pol"] == ("T" if transverse else "L")]
    for index, values in enumerate(actual):
        expected = q.new_tensor([v["reference"][0][str(index + 2)] for v in reference])
        torch.testing.assert_close(values, expected, rtol=3e-3, atol=1e-13)
