"""Signed Fourier–Bessel transforms with log-spline dipoles and Filon moments."""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.special import hankel1e, j0, spherical_jn


def fourier_bessel(
    r,
    amplitude,
    k,
    *,
    rmax=None,
    panels=8192,
    moment_order=24,
    spline_degree=5,
) -> np.ndarray:
    """Compute 2*pi*integral_0^rmax r*J0(kr)*(1-N(r)) dr without sign clipping.

    N is interpolated in (ln r, ln N), using degree five by default. Cubic
    reconstruction of sparse smooth data can add a spurious oscillating high-k
    tail; degree three remains available for diagnostics. No data points or
    Fourier values are filtered. Small radii continue the actual
    endpoint slope, including slopes above two. Beyond the table N=1. Filon
    Fourier moments resolve oscillatory panels without sampling every period.
    """
    r = np.asarray(r, dtype=np.float64)
    values = np.asarray(amplitude, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    scalar = values.ndim == 1
    values = np.atleast_2d(values)
    if (
        r.ndim != 1
        or len(r) < 3
        or values.shape[1] != len(r)
        or k.ndim != 1
        or np.any(k <= 0)
        or np.any(np.diff(r) <= 0)
        or r[0] <= 0
        or not np.isfinite(values).all()
        or not np.isfinite(r).all()
        or not np.isfinite(k).all()
        or np.any(values < 0)
        or np.any(values > 1)
    ):
        raise ValueError("finite ordered positive radii/k and amplitudes in [0,1] are required")
    if spline_degree not in (3, 5, 7):
        raise ValueError("spline_degree must be 3, 5, or 7")
    if spline_degree > 3 and len(r) <= spline_degree:
        raise ValueError(f"degree-{spline_degree} interpolation needs {spline_degree + 1} radii")
    rmax = float(r[-1] if rmax is None else rmax)
    if rmax <= r[0] or not np.isfinite(rmax) or panels < 16 or moment_order < 12:
        raise ValueError("invalid Fourier domain or quadrature resolution")
    # Include every original data knot: no Filon panel straddles an interpolant knot.
    edges = np.unique(
        np.r_[0, np.geomspace(r[0] * 1e-3, rmax, panels + 1), r[(r > 0) & (r < rmax)], rmax]
    )
    left, right = edges[:-1], edges[1:]
    centre, half = (left + right) / 2, (right - left) / 2
    lobatto = np.array([-1.0, -np.sqrt(3 / 7), 0.0, np.sqrt(3 / 7), 1.0])
    nodes = centre[:, None] + half[:, None] * lobatto
    nodes[:, 0], nodes[:, -1] = left, right
    s_values = []
    logr = np.log(r)
    for row in values:
        logn_data = np.log(np.maximum(row, 1e-300))
        spline = (
            CubicSpline(logr, logn_data, bc_type="natural")
            if spline_degree == 3
            else make_interp_spline(logr, logn_data, k=spline_degree)
        )
        safe = np.maximum(nodes, np.finfo(float).tiny)
        logs = np.log(safe)
        logn = spline(np.clip(logs, logr[0], logr[-1]))
        below = logs < logr[0]
        slope = float(spline(logr[0], 1))
        if row[0] > 0 and slope <= 0:
            raise ValueError("small-r continuation requires a positive dipole slope")
        logn[below] = np.log(max(row[0], 1e-300)) + slope * (logs[below] - logr[0])
        # Coordinate-space interpolation respects N<=1; Fourier values remain signed.
        s = -np.expm1(np.minimum(logn, 0))
        s[nodes == 0] = 1
        s[nodes > r[-1]] = 0
        s_values.append(s)
    s_values = np.stack(s_values)
    active = np.any(s_values != 0, axis=(0, 2))
    left, right, centre, half = (x[active] for x in (left, right, centre, half))
    s_values = s_values[:, active]
    t, weights = leggauss(moment_order)
    basis = np.ones((moment_order, 5))
    for i in range(5):
        for j in range(5):
            if i != j:
                basis[:, i] *= (t - lobatto[j]) / (lobatto[i] - lobatto[j])
    radii = centre[:, None] + half[:, None] * t
    projection = legvander(t, moment_order - 1).T * weights[None, :]
    projection *= (2 * np.arange(moment_order) + 1)[:, None] / 2
    result = np.empty((len(values), len(k)))
    for index, momentum in enumerate(k):
        frequency = momentum * half
        low = frequency <= 4
        moments = np.empty((len(half), 5))
        moments[low] = half[low, None] * np.einsum(
            "pq,qi->pi",
            radii[low] * j0(momentum * radii[low]) * weights,
            basis,
        )
        if np.any(~low):
            order = np.arange(moment_order)
            fourier = (
                2 * (1j ** order[:, None]) * spherical_jn(order[:, None], frequency[None, ~low])
            )
            oscillatory = fourier.T @ projection
            envelope = radii[~low] * hankel1e(0, momentum * radii[~low])
            moments[~low] = half[~low, None] * np.real(
                np.exp(1j * momentum * centre[~low, None]) * ((oscillatory * envelope) @ basis)
            )
        result[:, index] = 2 * np.pi * np.einsum("pq,cpq->c", moments, s_values)
    return result[0] if scalar else result
