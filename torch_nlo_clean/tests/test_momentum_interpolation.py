"""An analytic positive algebraic tail detects interpolation ringing at high k."""

import math

import numpy as np

from nlo_torch.numerics.momentum import fourier_bessel


def test_smooth_positive_high_k_tail_is_resolved_without_cubic_ringing():
    # S(r)=(1+a*r)*exp(-a*r), with exact 2D Fourier transform below.
    # Its r^2 small-r amplitude and k^-5 tail probe the seed-52 error regime.
    a = 0.2
    r = np.geomspace(1e-5, 1000, 571)
    x = a * r
    N = -np.expm1(-x) - x * np.exp(-x)
    small = x < 0.05
    N[small] = sum(
        (-1)**n * (n - 1) * x[small]**n / math.factorial(n) for n in range(2, 20)
    )
    k = np.geomspace(5, 100, 201)
    exact = 6 * np.pi * a**3 / (a * a + k * k)**2.5
    actual = fourier_bessel(r, N, k)
    assert bool((actual > 0).all())
    np.testing.assert_allclose(actual, exact, rtol=0.004, atol=0)
